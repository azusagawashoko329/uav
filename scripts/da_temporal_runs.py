"""Bookkeeping for a synchronized set of independent DA runs."""
import csv
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from contextlib import contextmanager

import torch
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from scripts.da_publication_scene import ROOT, now, save_json, sha


def read(path):
    return json.loads(path.read_text())


def metrics(y, s):
    assert np.isfinite(s).all() and len(s) == len(y)
    f, t, _ = roc_curve(y, s)
    return dict(auc_percent=float(100*roc_auc_score(y, s)), eer=float(f[np.argmin(abs(1-t-f))]))


def scores(path, paths, root, y, scores):
    with path.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['video', 'frame', 'label', *scores])
        for p, label, *values in zip(paths, y, *scores.values(), strict=True):
            writer.writerow([p.parent.relative_to(root), p.name, int(label), *map(float, values)])


class Run:
    def __init__(self, dst, path, src, devices=None):
        self.dst, self.exp = dst, dst / path
        self.cfg = read(ROOT / path / 'config.json')
        self.record = read(ROOT / path / 'record.json')
        self.key = self.cfg['key']
        assert self.record['status'] == 'planned'
        assert sha(self.exp / 'config.json') == sha(ROOT / path / 'config.json')
        assert not (self.exp / 'results').exists()
        rid = now() + '_' + self.exp.name
        gpu_info = (dict(devices=devices) if devices is not None else
                    dict(gpu=torch.cuda.get_device_name(), gpu_id=os.environ['CUDA_VISIBLE_DEVICES']))
        self.run = dict(run_id=rid, seed=self.cfg['seed'], status='running', started_at=now(), source_commit=src,
                        data_root=self.cfg['data_root'], split_fingerprints={}, checkpoint_sha256={},
                        script=self.record['scripts'][0], command=[sys.executable, *sys.argv],
                        environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                                         **gpu_info),
                        log=f'logs/{rid}.log', outputs=[])
        self.record.update(status='running', runs=[self.run], source_commit=src)
        self.results = self.exp / 'results'
        self.results.mkdir()
        (self.exp / 'logs').mkdir(exist_ok=True)
        self.log('start', self.run)
        self.scenes = {}
        self.save()

    def log(self, *args):
        with (self.exp / self.run['log']).open('a') as out:
            print(now(), *args, file=out)
        print(now(), self.key, *args, flush=True)

    def save(self):
        save_json(self.exp / 'record.json', self.record)

    def add_scene(self, scene, stats):
        self.scenes[scene] = stats
        self.log(scene, stats)
        self.run['peak_reserved_mib'] = torch.cuda.max_memory_reserved() // 2**20
        save_json(self.results / f'{scene}.json', stats)
        self.save()

    def finish(self, status):
        if status == 'completed':
            assert set(self.scenes) == set(self.cfg['scenes'])
            macro = {k: {m: float(np.mean([s[k][m] for s in self.scenes.values()]))
                         for m in ('auc_percent', 'eer')} for k in self.cfg['metrics']}
            self.log('macro', macro)
            save_json(self.results / 'summary.json', dict(macro=macro, scenes=self.scenes))
            self.record['result_summary'] = 'results/summary.json'
        self.record['status'] = status
        self.run.update(status=status, ended_at=now())
        self.log(status)
        entries = []
        for name in ['logs', 'results', 'ckpt']:
            for p in sorted((self.exp / name).glob('*')):
                rel = str(p.relative_to(self.exp))
                self.run['outputs'].append(rel)
                entries.append(dict(path=rel, producer_script=self.run['script'], run_id=self.run['run_id'],
                                    inputs=['config.json', self.cfg['source'], 'record.json#runs/0/split_fingerprints'],
                                    status='present', size_bytes=p.stat().st_size, sha256=sha(p),
                                    storage='local ignored' if name == 'ckpt' else 'git'))
        save_json(self.exp / 'artifacts.json', dict(schema_version=2, artifacts=entries))
        self.save()


@contextmanager
def runs():
    dst = Path(sys.argv[1]).resolve()
    src = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain'], cwd=ROOT)
    budgets = [read(ROOT / p / 'config.json').get('gpu_budget', {}) for p in sys.argv[2:]]
    assert budgets and all(b == budgets[0] for b in budgets)
    assert torch.cuda.mem_get_info()[0] > budgets[0].get('min_free_mib', 18432)*2**20
    torch.cuda.set_per_process_memory_fraction(budgets[0].get('fraction', .34))
    torch.manual_seed(read(ROOT / sys.argv[2] / 'config.json')['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    jobs = []
    try:
        for path in sys.argv[2:]:
            jobs.append(Run(dst, Path(path), src))
        yield jobs
    except BaseException:
        for job in jobs:
            job.log(traceback.format_exc())
            job.finish('failed')
        raise
    else:
        for job in jobs:
            job.finish('completed')
