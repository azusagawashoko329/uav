"""End the original sequential DA job after its last assigned scene is durable."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import sys

from scripts.da_grouped_chain_report import MAIN, GL

KEYS = MAIN[:4] + [k for k in GL if k.startswith('gl_')]
PREFIX = ('railway', 'solar', 'vehicle', 'highway', 'bike')
SUFFIX = ('crossroads', 'farmland')
SOURCE = '6d63db1e60962a494a335990ba3979449cd285a2'


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    tmp = p.with_suffix('.boundary.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(p)


def ready(p):
    # add_scene writes the scene JSON atomically after scores and checkpoint.
    return all((p / 'results' / f'{s}.json').is_file() for s in PREFIX)


def verify(p):
    run = read(p/'record.json')['runs'][0]
    for s in PREFIX:
        assert len(read(p/'results'/f'{s}_trajectory.json')) == 30
        assert read(p/'results'/f'{s}.json')['frames'] > 0
        assert (p/'results'/f'{s}_scores.csv').stat().st_size
        assert (p/'ckpt'/f'{s}_final.pth').is_file() and s in run['checkpoint_sha256']


def archive(p, new):
    record = read(p/'record.json')
    run = record['runs'][0]
    assert run['status'] == 'running' and run['source_commit'] == SOURCE
    now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    reason = f'Cancelled after five complete scenes. Remaining scenes assigned to {new.name}.'
    with (p/run['log']).open('a') as out:
        print(now, reason, file=out)
    artifacts = []
    for folder in ['logs','results','ckpt']:
        for file in sorted((p/folder).iterdir()):
            hasher = hashlib.sha256()
            with file.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            rel = str(file.relative_to(p))
            if folder == 'ckpt':
                assert digest == run['checkpoint_sha256'][file.stem.removesuffix('_final')]
            artifacts.append(dict(path=rel, producer_script=run['script'], run_id=run['run_id'],
                                  inputs=['config.json', read(p/'config.json')['source'],
                                          'record.json#runs/0/split_fingerprints'],
                                  status='present', size_bytes=file.stat().st_size, sha256=digest,
                                  storage='local ignored' if folder == 'ckpt' else 'git'))
    run.update(status='cancelled', ended_at=now, reason=reason, completed_scenes=list(PREFIX),
               outputs=[a['path'] for a in artifacts])
    record.update(status='cancelled', continuation=str(new.relative_to(p.parents[3])))
    save(p/'artifacts.json', dict(schema_version=2, artifacts=artifacts))
    save(p/'record.json', record)


def watch(root, pid):
    base = root/'experiments/da/aggregation'
    old = [base/f'20261215_grouped_chain_{k}_s42' for k in KEYS]
    new = [base/f'20261215_grouped_split_{k}_s42' for k in KEYS]
    fd = os.pidfd_open(pid)
    cmd = (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    assert cmd[1] == '-u' and cmd[3] == str(root)
    assert set(cmd[4:]) == {str(p.relative_to(root)) for p in old}
    for p, q in zip(old, new, strict=True):
        run = read(p/'record.json')['runs'][0]
        assert run['source_commit'] == SOURCE and run['environment']['gpu_id'] == '0'
        assert run['command'] == cmd[:1]+cmd[2:] and run['status'] == 'running'
        a, b = read(p/'config.json'), read(q/'config.json')
        assert a['scenes'] == [*PREFIX, *reversed(SUFFIX)] and b['scenes'] == list(SUFFIX)
        assert all(b[k] == v for k,v in a.items() if k not in ('scenes','environment','gpu_budget'))
        assert read(q/'record.json')['status'] in ('running', 'completed')
    print('Watching original PID', pid, 'until all ten bike evaluations are saved', flush=True)
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    while not all(ready(p) for p in old):
        if poll.poll(250 if ready(old[0]) else 5000):
            raise RuntimeError('Original process ended before assigned scenes finished')
    if any(read(q/'record.json')['status'] not in ('running','completed') for q in new):
        raise RuntimeError('5880 failed. Leave A6000 running as fallback.')
    for p in old:
        verify(p)
        assert not any((p/'results'/f'{s}_trajectory.json').exists() for s in SUFFIX)
    # pidfd cannot redirect to a reused PID. Never signal other workers on the device.
    signal.pidfd_send_signal(fd, signal.SIGTERM)
    if not poll.poll(60000):
        raise RuntimeError('Original process did not exit')
    for p,q in zip(old, new, strict=True):
        archive(p,q)
    print('A6000 stopped at scene boundary, five scenes per variant verified', flush=True)


if __name__ == '__main__':
    watch(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
