import ast
import csv
import json
import subprocess
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve

audit = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(audit.parents[3]))
from scripts.da_publication_scene import now, sha, save_json

config = json.loads((audit / 'config.json').read_text())
source = Path(config['input'])
record = json.loads((audit / 'record.json').read_text())
prior = json.loads((source / 'record.json').read_text())['runs'][0]
rid, commit = sys.argv[1:]
assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == commit
assert record['status'] == 'planned'
log = f'logs/{rid}.log'
run = dict(run_id=rid, seed=42, source_commit=commit, started_at=now(), script='scripts/audit.py',
           command=[sys.executable, *sys.argv], environment=dict(python=sys.version, sklearn=sklearn.__version__,
           numpy=np.__version__), log=log, data_root=prior['data_root'], split_fingerprints=prior['split_fingerprints'],
           input_run_id=prior['run_id'], outputs=[log], status='running')
record.update(runs=[run], source_commit=commit, status='running')
save_json(audit / 'record.json', record)


def check():
    for item in json.loads((source / 'artifacts.json').read_text())['artifacts']:
        assert sha(source / item['path']) == item['sha256']
    results = {}
    for line in (source / prior['log']).read_text().splitlines():
        if " {'base':" in line:
            _, scene, value = line.split(' ', 2)
            assert scene not in results
            results[scene] = ast.literal_eval(value)
    assert set(results) == set(config['scenes'])
    for scene, data in results.items():
        name = f'results/{scene}_scores.csv'
        with (source / name).open() as f, (Path(config['archive']) / name).open() as g:
            rows, old = list(csv.DictReader(f)), list(csv.DictReader(g))
        assert len(rows) == len(old) == data['frames']
        for a, b in zip(rows, old, strict=True):
            assert all(a[k] == b[k] for k in ('video', 'frame', 'label'))
        y = [int(r['label']) for r in rows]
        values = {k: np.array([float(r[k]) for r in rows]) for k in ('base', 'matched')}
        values['archived'] = np.array([float(r['anomaly_score']) for r in old])
        assert np.max(abs(values['base'] - values['archived'])) == data['max_baseline_error']
        videos = set()
        smooth = []
        for video, it in groupby(rows, lambda r: r['video']):
            assert video not in videos
            videos.add(video)
            a = np.array([float(r['base']) for r in it], dtype=np.float32)
            b = a.copy()
            b[:-1] += config['weight'] * (a[1:] - a[:-1])
            b[1:] += config['weight'] * (a[:-1] - a[1:])
            smooth.extend(b)
        assert len(videos) == data['videos']
        values['scalar_control'] = smooth
        for k, s in values.items():
            fpr, tpr, _ = roc_curve(y, s)
            assert abs(100 * roc_auc_score(y, s) - data[k]['auc_percent']) < 1e-8
            assert abs(fpr[np.argmin(abs(1-tpr-fpr))] - data[k]['eer']) < 1e-8
        print(scene, len(rows), len(videos), 'verified', flush=True)
    totals = {k: sum(d[k] for d in results.values()) for k in ('frames', 'videos')}
    keys = ('base', 'matched', 'scalar_control', 'fixed_patch_control', 'archived')
    macro = {k: {m: float(np.mean([d[k][m] for d in results.values()]))
                 for m in ('auc_percent', 'eer')} for k in keys}
    print(totals, macro, flush=True)
    save_json(audit / 'results/summary.json', dict(totals=totals, macro=macro, scenes=results))


try:
    check()
    run['outputs'].append('results/summary.json')
    record['result_summary'] = 'results/summary.json'
    run['status'] = 'completed'
except BaseException:
    run['status'] = 'failed'
    raise
finally:
    run['ended_at'] = now()
    record['status'] = run['status']
    save_json(audit / 'record.json', record)
