"""Run independent scene/teacher batches from a shared queue, one per available GPU."""
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch

from model.temporal_patch import local_mask
from scripts.da_temporal_train import train_scene
from scripts.da_temporal_runs import ROOT, Run, now, read, save_json, sha


class SceneRun(Run):
    """Workers own scene files. Only the scheduler writes the aggregate record."""
    def __init__(self, dst, path, scene):
        self.dst, self.exp = dst, dst / path
        self.results = self.exp / 'results'
        self.cfg = read(ROOT / path / 'config.json')
        self.key = self.cfg['key']
        self.scenes = {}
        self.scene = scene
        parent = read(self.exp / 'record.json')['runs'][0]
        assert scene in self.cfg['scenes'] and parent['seed'] == self.cfg['seed']
        assert parent['scene_jobs'][scene]['gpu_id'] == os.environ['CUDA_VISIBLE_DEVICES']
        self.run = dict(run_id=parent['run_id'], source_commit=parent['source_commit'],
                        seed=parent['seed'], gpu=torch.cuda.get_device_name(), scene=scene,
                        gpu_id=os.environ['CUDA_VISIBLE_DEVICES'], split_fingerprints={},
                        log=f"logs/{parent['run_id']}_{scene}.log", checkpoint_sha256={})
        self.log('worker', self.run, 'pid', os.getpid())
        self.save()

    def save(self):
        save_json(self.results / f'{self.scene}_run.json', self.run)


def worker(dst, scene, paths):
    cfg = read(ROOT / paths[0] / 'config.json')
    cap = cfg['gpu_budget']
    torch.cuda.set_per_process_memory_fraction(cap['fraction'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    jobs = [SceneRun(dst, p, scene) for p in paths]
    try:
        train_scene(jobs, scene, local_mask('cuda'))
        for job in jobs:
            assert scene in job.scenes
            job.log('completed', scene)
    except BaseException:
        for job in jobs:
            job.log(traceback.format_exc())
        raise


def device_info():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.free',
                                      '--format=csv,noheader,nounits'], text=True)
    return {i: (name, int(free)) for i, name, free in
            (line.split(', ') for line in output.strip().splitlines())}


def plan(jobs):
    groups = defaultdict(list)
    cfg = jobs[0].cfg
    for job in jobs:
        for key in ('seed', 'scenes', 'epochs', 'source', 'order_manifest', 'gpu_budget', 'queue'):
            assert job.cfg[key] == cfg[key]
        groups[job.cfg['pack']].append(job)
    # A short first comparison, then longer jobs first to limit the idle tail.
    q = cfg['queue']
    frames = {s: read(ROOT / cfg['source'] / 'results' / f'{s}.json')['train_frames']
              for s in cfg['scenes']}
    tasks = [(s, g, batch) for s in cfg['scenes'] for g, batch in groups.items()]
    def priority(item):
        s, g, _ = item
        pair = [s, g]
        if pair in q['first']:
            return (0, q['first'].index(pair))
        return (1, -frames[s] * q['relative_cost'][g])
    return sorted(tasks, key=priority)


def launch(dst, task, gpu):
    scene, group, batch = task
    paths = [str(job.exp.relative_to(dst)) for job in batch]
    cmd = [sys.executable, '-u', '-m', 'scripts.da_temporal_queue', '--worker',
           str(dst), scene, *paths]
    for job in batch:
        tasks = job.run.setdefault('scene_jobs', {})
        assert scene not in tasks
        tasks[scene] = dict(gpu_id=gpu, status='running', started_at=now(), command=cmd)
        job.log('dispatch', scene, group, 'GPU', gpu)
        job.save()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
    print(now(), 'started', scene, group, 'GPU', gpu, 'pid', proc.pid, flush=True)
    return proc


def collect(task, proc):
    scene, group, batch = task
    for job in batch:
        item = job.run['scene_jobs'][scene]
        item.update(ended_at=now(), exit_code=proc.returncode, pid=proc.pid)
        result = job.results / f'{scene}.json'
        state = job.results / f'{scene}_run.json'
        if state.exists():
            info = read(state)
            assert info['run_id'] == job.run['run_id'] and info['gpu_id'] == item['gpu_id']
            for key in ('checkpoint_sha256', 'split_fingerprints'):
                job.run[key].update(info[key])
            item['log'] = info['log']
            item['peak_reserved_mib'] = info.get('peak_reserved_mib')
            job.run['peak_reserved_mib'] = max(job.run.get('peak_reserved_mib', 0),
                                               info.get('peak_reserved_mib', 0))
        ok = (proc.returncode == 0 and result.exists() and
              scene in job.run['checkpoint_sha256'] and scene in job.run['split_fingerprints'])
        item['status'] = 'completed' if ok else 'failed'
        if ok:
            job.scenes[scene] = read(result)
        job.log('return', group, scene, item['status'], 'GPU', item['gpu_id'], 'exit', proc.returncode)
        job.save()
        tasks = job.run['scene_jobs']
        if (len(tasks) == len(job.cfg['scenes']) and
                all(t['status'] != 'running' for t in tasks.values())):
            job.finish('completed' if len(job.scenes) == len(tasks) else 'failed')


def schedule(dst, paths):
    assert paths and len(paths) == len(set(paths))
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)
    src = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for path in paths:
        assert not path.is_absolute() and '..' not in path.parts
        assert sha(ROOT/path/'config.json') == sha(dst/path/'config.json')
        assert read(dst/path/'record.json')['status'] == 'planned'
        assert not (dst/path/'results').exists()
    cfg = read(ROOT / paths[0] / 'config.json')
    info = device_info()
    devices = {dev: info[dev][0] for dev in cfg['queue']['devices']}
    jobs = [Run(dst, p, src, devices=devices) for p in paths]
    todo = plan(jobs)
    print(now(), 'queue', len(todo), 'batches', len(jobs), 'experiments', devices, flush=True)
    active = {}
    while todo or active:
        for gpu, (task, proc) in list(active.items()):
            if proc.poll() is not None:
                collect(task, proc)
                del active[gpu]
        if todo and len(active) < len(devices):
            info = device_info()
            for gpu in devices:
                if not todo or gpu in active or info[gpu][1] < cfg['gpu_budget']['min_free_mib']:
                    continue
                task = todo.pop(0)
                active[gpu] = (task, launch(dst, task, gpu))
        if todo or active:
            time.sleep(5)
    failed = [j.key for j in jobs if j.record['status'] != 'completed']
    print(now(), 'queue finished, failed variants', failed, flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    assert sys.argv[1] == '--worker'
    worker(Path(sys.argv[2]), sys.argv[3], [Path(p) for p in sys.argv[4:]])
