"""Offline paired DA evaluation. Keep adjacent pairs across loader batches."""
import csv
import json
import os
import subprocess
import sys
import traceback
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision import transforms as T

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.da_publication_scene import Frames, SCENES, now, save_json, sha
from scripts.render_da_heatmaps import read_test_frames
from model.publication_rd import build_publication_model, model_spec, publication_match
from model.teacher import build_appearance_teacher

C = json.loads((EXP / 'config.json').read_text())
SOURCE = ROOT / C['source']
DEVICE = C['device']
W = C['neighbor_weight']


def aggregate(errors):
    values = errors.topk(C['topk'], dim=-1).values.mean(-1).reshape(-1, 4, 3)
    return ((1-C['alpha']) * values.mean(-1) + C['alpha'] * values.amax(-1)).mean(1)


def smooth(x):
    y = x.clone()
    y[:-1] += W * (x[1:] - x[:-1])
    y[1:] += W * (x[:-1] - x[1:])
    return y


def temporal(errors, forward, backward):
    """forward[t,i] is the index matched in frame t+1. No wrap at endpoints."""
    y = errors.clone()
    for dest, center, src, index in [(y[:-1], errors[:-1], errors[1:], forward),
                                      (y[1:], errors[1:], errors[:-1], backward)]:
        matched = src.gather(2, index[:, None].expand_as(src))
        dest.add_(matched - center, alpha=W)
    return y


def infer_video(paths, teacher, bn, dec, tf, outside):
    ids = np.array([int(p.stem) for p in paths])
    assert len(ids) > 1 and (np.diff(ids) == 1).all()
    loader = DataLoader(Frames(paths, tf), batch_size=C['batch'], num_workers=C['workers'],
                        shuffle=False, pin_memory=True)
    prev = None
    errors, raw, forward, backward = [], [], [], []
    for batch in loader:
        taps = teacher(batch.to(DEVICE, non_blocking=True))['patches']
        rec = dec(bn(taps))
        raw.append(publication_match(taps, rec, C['variant']))
        errors.append(torch.stack([1 - F.cosine_similarity(a, b, dim=-1)
                                   for a, b in zip(taps, rec, strict=True)], 1))
        z = F.normalize(taps[C['match_tap']], dim=-1)
        if prev is not None:
            z = torch.cat([prev, z])
        prev = z[-1:].clone()
        sim = torch.bmm(z[:-1], z[1:].transpose(1, 2))
        sim.masked_fill_(outside, -torch.inf)
        forward.append(sim.argmax(2))
        backward.append(sim.argmax(1))
    d, base, f, b = map(torch.cat, (errors, raw, forward, backward))
    assert len(f) == len(b) == len(paths) - 1
    assert torch.allclose(aggregate(d), base, atol=1e-7)
    idx = torch.arange(256, device=DEVICE).expand_as(f)
    fixed = smooth(d)
    assert torch.allclose(temporal(d, idx, idx.clone()), fixed, atol=1e-7)
    assert not (outside[idx, f] | outside[idx, b]).any()
    scores = torch.stack([base, aggregate(temporal(d, f, b)), smooth(base), aggregate(fixed)], 1)
    assert scores.isfinite().all()
    moved = int((f != idx).sum() + (b != idx).sum())
    return scores.cpu().numpy(), moved, 2 * f.numel()


def metrics(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    return dict(auc_percent=float(100 * roc_auc_score(labels, scores)),
                eer=float(fpr[np.argmin(abs(1 - tpr - fpr))]))


@torch.inference_mode()
def evaluate(run, weights):
    torch.manual_seed(C['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    teacher = build_appearance_teacher(layers=model_spec(C['variant'])['taps']).to(DEVICE).eval()
    tf = T.Compose([T.Resize((C['image_size'],)*2), T.ToTensor(),
                    T.Normalize(teacher.img_mean, teacher.img_std)])
    bn, dec = build_publication_model(C['variant'], C['seed'])
    bn.to(DEVICE).eval()
    dec.to(DEVICE).eval()
    axis = torch.arange(16, device=DEVICE)
    xy = torch.cartesian_prod(axis, axis)
    outside = (xy[:, None] - xy[None]).abs().amax(-1) > C['patch_radius']
    all_results = {}
    names = ['base', 'matched', 'scalar_control', 'fixed_patch_control']
    for scene in C['scenes']:
        ref = json.loads((SOURCE / 'results' / f'{scene}.json').read_text())
        checkpoint = weights / C['source'] / 'ckpt' / f'{scene}_final.pth'
        digest = sha(checkpoint)
        assert digest == ref['checkpoint_sha256']
        run['checkpoint_sha256'][scene] = digest
        state = torch.load(checkpoint, map_location='cpu')
        bn.load_state_dict(state['ocbe_state_dict'], strict=True)
        dec.load_state_dict(state['student_state_dict'], strict=True)
        root = Path(C['data_root']) / SCENES[scene]
        print(now(), scene, 'checking frames', flush=True)
        paths, labels, expected, fingerprint = read_test_frames(
            root, SOURCE / 'results' / f'{scene}_scores.csv', ref['frames'])
        run['split_fingerprints'][scene] = fingerprint
        scores, moved, pairs = [], 0, 0
        for v, group in groupby(paths, key=lambda p: p.parent):
            x, shifts, count = infer_video(list(group), teacher, bn, dec, tf, outside)
            scores.append(x)
            moved += shifts
            pairs += count
            print(now(), scene, v.relative_to(root), len(x), flush=True)
        x = np.concatenate(scores)
        maxerr = float(np.abs(x[:, 0] - expected).max())
        assert maxerr < C['baseline_tolerance'], maxerr
        result = {name: metrics(labels, col) for name, col in zip(names, x.T, strict=True)}
        result.update(frames=len(paths), videos=len(scores), moved_fraction=moved/pairs,
                      max_baseline_error=maxerr, archived=metrics(labels, expected))
        all_results[scene] = result
        print(now(), scene, result, flush=True)
        with (EXP / 'results' / f'{scene}_scores.csv').open('x') as out:
            writer = csv.writer(out, lineterminator='\n')
            writer.writerow(['video', 'frame', 'label', 'base', 'matched'])
            for path, label, row in zip(paths, labels, x, strict=True):
                writer.writerow([path.parent.relative_to(root), path.name, label,
                                 float(row[0]), float(row[1])])
    macro = {key: {m: float(np.mean([s[key][m] for s in all_results.values()]))
                   for m in ['auc_percent', 'eer']} for key in names + ['archived']}
    assert sum(s['frames'] for s in all_results.values()) == 35853
    assert sum(s['videos'] for s in all_results.values()) == 22
    save_json(EXP / 'results/summary.json', dict(macro=macro, scenes=all_results))
    print(now(), macro, flush=True)


if __name__ == '__main__':
    weights, commit, rid = sys.argv[1:]
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == commit
    record = json.loads((EXP / 'record.json').read_text())
    assert record['status'] == 'planned'
    run = dict(run_id=rid, source_commit=commit, started_at=now(), seed=C['seed'],
               data_root=C['data_root'], split_fingerprints={}, checkpoint_sha256={},
               environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                                gpu=torch.cuda.get_device_name(), gpu_id=os.environ.get('CUDA_VISIBLE_DEVICES')),
               script='scripts/evaluate.py', log=f'logs/{rid}.log', command=[sys.executable, *sys.argv],
               status='running')
    record.update(source_commit=commit, runs=[run], status='running')
    save_json(EXP / 'record.json', record)
    (EXP / 'results').mkdir(exist_ok=True)
    try:
        evaluate(run, Path(weights))
        record['result_summary'] = 'results/summary.json'
        run['status'] = 'completed'
    except BaseException:
        run['status'] = 'failed'
        traceback.print_exc()
        raise
    finally:
        record['status'] = run['status']
        run['ended_at'] = now()
        run['outputs'] = [run['log']] + sorted(str(p.relative_to(EXP)) for p in (EXP/'results').iterdir())
        save_json(EXP / 'record.json', record)
