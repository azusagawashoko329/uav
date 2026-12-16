"""Matched DA training controls, only the fixed teacher computation is shared."""
import gc
import hashlib
import math
import time
import random
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from model.teacher import build_appearance_teacher
from model.temporal_patch import aggregate, local_mask, offset, patch_errors
from scripts.da_publication_scene import Frames, SCENES, data_manifest, frame_key, save_torch
from scripts.da_temporal_eval import architecture, video
from scripts.da_temporal_runs import ROOT, read, runs, save_json, sha, scores, metrics
from scripts.render_da_heatmaps import read_test_frames


def logits_to_weights(theta):
    return .5 * theta.sigmoid()


def expand_weights(w, taps=12):
    assert taps in (4, 12)
    return w.expand(4).repeat_interleave(taps // 4).view(1, taps, 1)


def train_layout(paths):
    """Center-frame indices are packed by video. No edge crosses a source video."""
    paths = sorted(paths, key=lambda p: (p.parent, frame_key(p)))
    frame = np.arange(len(paths))
    layout = np.stack([frame-1, frame, frame+1], axis=1)
    start = 0
    for _, group in groupby(paths, key=lambda p: p.parent):
        nums = [frame_key(p) for p in group]
        assert (np.diff(nums) == 1).all()
        end = start + len(nums)
        layout[start, 0] = start
        layout[end-1, 2] = end-1
        start = end
    return paths, layout


def center_batches(size, generator):
    # Randomize cut points every epoch. Each center appears once before drop_last.
    shifted = torch.arange(size).roll(int(torch.randint(size, (), generator=generator)))
    blocks = shifted.split(16)
    order = torch.randperm(len(blocks), generator=generator)
    sequence = torch.cat([blocks[i] for i in order.tolist()])[:size // 64 * 64]
    return sequence.view(-1, 2, 32).numpy()


def cache(paths):
    # Store only CPU uint8 pixels, at most 3.1 GB for a DA scene. No test frames.
    data = torch.empty(len(paths), 3, 256, 256, dtype=torch.uint8)
    transform = T.Compose([T.Resize((256,256)), T.PILToTensor()])
    pos = 0
    for batch in DataLoader(Frames(paths, transform), batch_size=64, num_workers=6):
        data[pos:pos+len(batch)].copy_(batch)
        pos += len(batch)
    assert pos == len(paths)
    return data


@torch.no_grad()
def features(images, triplets, teacher, norm, mask):
    # Overlapping windows use one copy of a given frame, including at clip boundaries.
    distinct, inv = np.unique(triplets.reshape(-1), return_inverse=True)
    left, center, right = torch.as_tensor(inv.reshape(-1,3), device='cuda').unbind(1)
    x = images.index_select(0, torch.from_numpy(distinct)).cuda().float().div_(255)
    taps = teacher(norm(x))['patches']
    z = F.normalize(taps[-1], dim=-1)
    q = z.index_select(0, center)
    correspondences = []
    for index in (left, right):
        keys = z.index_select(0, index).transpose(1, 2)
        ids = torch.bmm(q, keys).masked_fill_(mask, -torch.inf).argmax(2)
        ids = torch.where((center == index)[:, None], torch.arange(256, device='cuda'), ids)
        correspondences.append((index, ids))
    return taps, center, correspondences


def responses(d, center, links):
    base = d.index_select(0, center)
    aligned = [d.index_select(0, idx).gather(2, pos[:, None].expand_as(base)) for idx, pos in links]
    return base, ((aligned[0] - base) + (aligned[1] - base)) * .5


@torch.no_grad()
def analytic(theta, fused, change, alpha=.5):
    """Exact subgradient for selected Top-5 indices and PyTorch max tie breaking."""
    top, pos = fused.topk(5, -1)
    group = top.mean(-1).reshape(-1, 4, fused.size(1)//4)
    slope = change.gather(2, pos).mean(-1).reshape_as(group)
    peak = slope.gather(2, group.argmax(2, keepdim=True)).squeeze(2)
    by_group = ((1-alpha)*slope.mean(2) + alpha*peak).mean(0)/4
    sig = theta.sigmoid()
    return (.5*sig*(1-sig)) * (by_group if theta.numel() == 4 else by_group.sum())


class Arm:
    def __init__(self, job, steps):
        self.job = job
        self.cfg = job.cfg
        self.bn, self.dec, self.spec = architecture(self.cfg['variant'], self.cfg['seed'])
        if 'model' in self.cfg:
            assert self.spec == self.cfg['model']
        self.bn.cuda().train()
        self.dec.cuda().train()
        self.params = list(self.bn.parameters()) + list(self.dec.parameters())
        self.theta = None
        groups = [dict(params=self.params)]
        if self.cfg['coefficients']:
            self.theta = torch.nn.Parameter(torch.full((self.cfg['coefficients'],),
                                                        math.log(2/3), device='cuda'))
            groups.append(dict(params=[self.theta], weight_decay=0.))
        self.opt = torch.optim.AdamW(groups, lr=.0005, weight_decay=.05)
        self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, max_lr=.0005,
                                                        epochs=self.cfg['epochs'], steps_per_epoch=steps)
        self.history = []

    def weights(self):
        if self.theta is None:
            return torch.tensor([self.cfg['constant']], device='cuda')
        return logits_to_weights(self.theta)

    def micro(self, taps, centers, links, check):
        taps = [taps[i] for i in self.spec['taps']]
        alpha = self.spec['alpha']
        d = patch_errors(taps, self.dec(self.bn(taps)))
        base, delta = responses(d, centers, links)
        fused = base + expand_weights(self.weights(), len(taps)) * delta
        scores = aggregate(fused, alpha)
        loss = scores.mean()
        if check and self.theta is not None:
            hand = analytic(self.theta, fused, delta, alpha)
            auto = torch.autograd.grad(loss, self.theta, retain_graph=True)[0]
            torch.testing.assert_close(auto, hand, atol=1e-8, rtol=1e-4)
            # Isolate one center's loss so neighboring frames cannot contribute as centers.
            i = next(i for i, c in enumerate(centers) if all(idx[i] != c for idx, _ in links))
            grad = torch.autograd.grad(scores[i], d, retain_graph=True)[0]
            ids = torch.stack([links[0][0][i], centers[i], links[1][0][i]])
            mass = grad.index_select(0, ids).sum((1, 2))
            torch.testing.assert_close(mass, mass.new_tensor([.1, .8, .1]))
            self.job.log('gradient check', dict(analytic=hand.tolist(), autograd=auto.tolist(),
                                               left_center_right=mass.tolist()))
        (loss * .5).backward()
        return loss.detach() * .5

    def update(self):
        gradient = self.theta.grad.detach().clone() if self.theta is not None else None
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        return gradient

    def checkpoint(self, scene):
        p = self.job.exp / 'ckpt' / f'{scene}_final.pth'
        save_torch(p, dict(ocbe_state_dict=self.bn.state_dict(), student_state_dict=self.dec.state_dict(),
                           theta=None if self.theta is None else self.theta.detach().cpu(),
                           weights=self.weights().tolist(), seed=self.cfg['seed'], scene=scene,
                           split_fingerprint=self.job.run['split_fingerprints'][scene],
                           source_commit=self.job.run['source_commit'], run_id=self.job.run['run_id'],
                           epoch=self.cfg['epochs'], key=self.job.key))
        self.job.run['checkpoint_sha256'][scene] = sha(p)
        self.job.save()
        self.bn.eval()
        self.dec.eval()


def fit(arms, teacher, mask, scene, paths):
    paths, layout = train_layout(paths)
    images = cache(paths)
    norm = T.Normalize(teacher.img_mean, teacher.img_std)
    gen = torch.Generator().manual_seed(arms[0].cfg['seed'])
    start = time.monotonic()
    reference = arms[0].cfg.get('matched_grouped')
    if reference:
        schedule = read(ROOT / reference / 'results' / f'{scene}_trajectory.json')
        assert len(schedule) == arms[0].cfg['epochs']
    order_path = arms[0].cfg.get('order_manifest')
    if order_path:
        expected = read(ROOT / order_path)[scene]
        assert len(expected) == arms[0].cfg['epochs']
    for ep in range(arms[0].cfg['epochs']):
        batches = center_batches(len(paths), gen)
        digest = hashlib.sha256(batches.tobytes()).hexdigest()
        if reference:
            assert digest == schedule[ep]['order_sha256']
        if order_path:
            assert digest == expected[ep]
        losses = torch.zeros(len(arms), device='cuda')
        sums = [torch.zeros_like(a.theta) if a.theta is not None else None for a in arms]
        for step, batch in enumerate(batches):
            for micro, selected in enumerate(batch):
                taps, centers, links = features(images, layout[selected], teacher, norm, mask)
                for j, arm in enumerate(arms):
                    losses[j] += arm.micro(taps, centers, links, ep == step == micro == 0)
                del taps
            assert torch.isfinite(losses).all()
            for j, arm in enumerate(arms):
                grad = arm.update()
                if grad is not None:
                    sums[j] += grad
            if ep == step == 0:
                print(scene, 'first update, reserved MiB', torch.cuda.max_memory_reserved() // 2**20, flush=True)
        for arm, loss, total in zip(arms, losses, sums, strict=True):
            row = dict(epoch=ep+1, loss=loss.item()/len(batches), weights=arm.weights().tolist(),
                       gradient=None if total is None else (total/len(batches)).tolist(),
                       order_sha256=digest,
                       elapsed_s=round(time.monotonic()-start, 2))
            arm.history.append(row)
            arm.job.log(scene, row)
            save_json(arm.job.results / f'{scene}_trajectory.json', arm.history)
    for arm in arms:
        arm.checkpoint(scene)


@torch.no_grad()
def evaluate(arms, scene, root, teacher, mask):
    source = ROOT / arms[0].cfg['source'] / 'results'
    ref = read(source / f'{scene}.json')
    paths, y, _, test_hash = read_test_frames(root, source / f'{scene}_scores.csv', ref['frames'])
    tf = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize(teacher.img_mean, teacher.img_std)])
    models = [(a.bn, a.dec, a.spec) for a in arms]
    columns = [[] for _ in arms]
    for _, group in groupby(paths, key=lambda p: p.parent):
        outputs = video(list(group), teacher, models, tf, mask, 32)
        for arm, pieces, (d, f, b) in zip(arms, columns, outputs, strict=True):
            diff = offset(d, f, b)
            alpha = arm.spec['alpha']
            native = aggregate(d + expand_weights(arm.weights(), d.size(1)) * diff, alpha)
            pieces.append(torch.stack([aggregate(d, alpha), aggregate(d + .2 * diff, alpha), native]).cpu().numpy())
    for arm, col in zip(arms, columns, strict=True):
        if 'matched_grouped' in arm.cfg:
            ref = read(ROOT / arm.cfg['matched_grouped'] / 'results' / f'{scene}.json')
            assert test_hash == ref['test_fingerprint']
        values = dict(zip(arm.cfg['metrics'], np.concatenate(col, axis=1), strict=True))
        scores(arm.job.results / f'{scene}_scores.csv', paths, root, y, values)
        stats = {key: metrics(y, value) for key, value in values.items()}
        arm.job.add_scene(scene, dict(stats, weights=arm.weights().tolist(), frames=len(y),
                                      train_loss=arm.history[-1]['loss'], test_fingerprint=test_hash))


def train_scene(jobs, scene, mask):
    seed = jobs[0].cfg['seed']
    assert all(j.cfg['seed'] == seed for j in jobs)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root = Path(jobs[0].cfg['data_root']) / SCENES[scene]
    paths, _, fingerprint = data_manifest(root)
    ref = read(ROOT / jobs[0].cfg['source'] / 'results' / f'{scene}.json')
    assert len(paths) == ref['train_frames']
    if 'split_fingerprint' in ref:
        assert fingerprint == ref['split_fingerprint']
    for job in jobs:
        if 'matched_grouped' in job.cfg:
            old = read(ROOT / job.cfg['matched_grouped'] / 'record.json')
            assert fingerprint == old['runs'][0]['split_fingerprints'][scene]
        job.run['split_fingerprints'][scene] = fingerprint
        job.log(scene, len(paths), 'train frames, steps per epoch', len(paths)//64)
        job.save()
    teacher = build_appearance_teacher(layers=list(range(12))).cuda().eval()
    rng = torch.get_rng_state()
    arms = []
    for job in jobs:
        torch.set_rng_state(rng)
        arms.append(Arm(job, len(paths)//64))
    fit(arms, teacher, mask, scene, paths)
    evaluate(arms, scene, root, teacher, mask)


def main():
    with runs() as jobs:
        mask = local_mask('cuda')
        batches = {}
        for job in jobs:
            batches.setdefault(job.cfg.get('pack', 'default'), []).append(job)
        for scene in jobs[0].cfg['scenes']:
            for batch in batches.values():
                train_scene(batch, scene, mask)
                gc.collect()
                torch.cuda.empty_cache()
