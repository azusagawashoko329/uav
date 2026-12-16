"""Re-score DA variants in one pass over the frozen teacher and test videos."""
import csv
from itertools import groupby
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from model.teacher import build_appearance_teacher
from model.publication_rd import build_publication_model, model_spec
from model.bottleneck import OCBE
from model.student_structural import FourBlockGlobalLocalDecoder
from model.temporal_patch import aggregate, local_mask, match, offset, patch_errors
from scripts.da_publication_scene import Frames, SCENES
from scripts.da_temporal_runs import Path, ROOT, runs, read, sha, scores, metrics
from scripts.render_da_heatmaps import read_test_frames


def architecture(key, seed=42):
    if key.startswith('gl_'):
        _, order, ffn = key.split('_')
        bn = OCBE(n_taps=12)
        dec = FourBlockGlobalLocalDecoder(block_order=order.upper(), ffn_type=ffn)
        spec = model_spec('hap_rd')
        spec.update(order=order.upper(), ffn=ffn, label=key,
                    params=sum(p.numel() for m in (bn, dec) for p in m.parameters()))
    else:
        bn, dec = build_publication_model(key, seed)
        spec = model_spec(key)
    return bn, dec, spec


def student(job, scene):
    path = job.dst / job.cfg['source'] / 'ckpt' / f'{scene}_final.pth'
    ref = read(ROOT / job.cfg['source'] / 'results' / f'{scene}.json')
    digest = sha(path)
    assert digest == ref['checkpoint_sha256'] and ref['seed'] == job.cfg['seed']
    job.run['checkpoint_sha256'][scene] = digest
    state = torch.load(path, map_location='cpu')
    bn, dec, spec = architecture(job.key, job.cfg['seed'])
    bn.load_state_dict(state['ocbe_state_dict'], strict=True)
    dec.load_state_dict(state['student_state_dict'], strict=True)
    return bn.cuda().eval(), dec.cuda().eval(), spec


def video(paths, teacher, models, tf, mask, batch):
    nums = np.array([int(p.stem) for p in paths])
    assert len(paths) > 1 and (np.diff(nums) == 1).all()
    history = [[] for _ in models]
    prev, links = None, []
    for x in DataLoader(Frames(paths, tf), batch_size=batch, num_workers=6, pin_memory=True):
        full = teacher(x.cuda(non_blocking=True))['patches']
        z = F.normalize(full[-1], dim=-1)
        if prev is not None:
            z = torch.cat([prev, z])
        links.append(match(z, mask))
        prev = z[-1:].clone()
        for ds, (bn, dec, spec) in zip(history, models, strict=True):
            taps = [full[t] for t in spec['taps']]
            ds.append(patch_errors(taps, dec(bn(taps))))
    fwd, bwd = (torch.cat(parts) for parts in zip(*links))
    assert len(fwd) == len(bwd) == len(paths)-1
    for ds in history:
        yield torch.cat(ds), fwd, bwd


@torch.inference_mode()
def evaluate(jobs):
    teacher = build_appearance_teacher(layers=list(range(12))).cuda().eval()
    tf = T.Compose([T.Resize((256,256)), T.ToTensor(), T.Normalize(teacher.img_mean, teacher.img_std)])
    mask = local_mask('cuda')
    cfg = jobs[0].cfg
    for scene in cfg['scenes']:
        root = Path(cfg['data_root']) / SCENES[scene]
        src = ROOT / cfg['source'] / 'results'
        paths, y, _, fingerprint = read_test_frames(root, src/f'{scene}_scores.csv', read(src/f'{scene}.json')['frames'])
        models = [student(job, scene) for job in jobs]
        print(scene, 'loaded', flush=True)
        parts = [[] for _ in jobs]
        for v, group in groupby(paths, key=lambda p:p.parent):
            batches = video(list(group), teacher, models, tf, mask, cfg['batch'])
            for job, acc, (_, _, spec), (d, fwd, bwd) in zip(jobs, parts, models, batches, strict=True):
                base = aggregate(d, spec['alpha'])
                temporal = aggregate(d + job.cfg['lambda'] * offset(d, fwd, bwd), spec['alpha'])
                acc.append(torch.stack((base, temporal), 0).cpu().numpy())
            print(scene, v.relative_to(root), 'reserved MiB', torch.cuda.max_memory_reserved() // 2**20, flush=True)
        del models
        for job, acc in zip(jobs, parts, strict=True):
            job.run['split_fingerprints'][scene] = fingerprint
            base, temporal = np.concatenate(acc, axis=1)
            src = ROOT / job.cfg['source'] / 'results'
            with (src / f'{scene}_scores.csv').open() as f:
                archived = list(csv.DictReader(f))
            for p, label, row in zip(paths, y, archived, strict=True):
                assert (str(p.parent.relative_to(root)),p.name,label)==(row['video'],row['frame'],int(row['label']))
            prior = [float(r['anomaly_score']) for r in archived]
            err = float(np.max(np.abs(base - prior)))
            assert err < .001, (job.key, scene, err)
            scores(job.results/f'{scene}_scores.csv', paths, root, y, dict(base=base, temporal=temporal))
            job.add_scene(scene, dict(base=metrics(y,base), temporal=metrics(y,temporal),
                                      archived=metrics(y,prior), frames=len(y), max_error=err))


def main():
    with runs() as jobs:
        evaluate(jobs)
