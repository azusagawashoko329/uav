#!/usr/bin/env python3
"""Dynamically dispatch UIT appearance runs to physical GPUs."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def inventory():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True)
    return {
        int(index): {"uuid": uuid, "name": name, "memory_mb": int(used), "free_mib": int(free)}
        for index, uuid, name, used, free in (map(str.strip, row) for row in csv.reader(raw.splitlines()))
    }


def dispatch(args, root, source_root, source_commit, directories):
    event_paths = [d / "logs" / f"scheduler_{args.run_id}.jsonl" for d in directories.values()]

    def emit(kind, **fields):
        line = json.dumps({"time": now(), "run_id": args.run_id, "kind": kind, **fields}, ensure_ascii=False)
        for path in event_paths:
            with path.open("a") as stream:
                stream.write(line + "\n")
        print(line, flush=True)

    queue = deque(directories)
    needed = inventory()
    if len(set(args.gpus)) != len(args.gpus) or any(gpu not in needed for gpu in args.gpus):
        raise ValueError("GPU slots must be distinct available physical devices")
    running, failures = {}, []
    waiting = set()
    emit("start", pid=os.getpid(), sid=os.getsid(0), jobs=len(queue), gpus=args.gpus,
         source_commit=source_commit, min_free_mib=args.min_free_mib)
    while queue or running:
        for gpu, (process, variant, log) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            emit("finish", variant=variant, gpu=gpu, pid=process.pid, returncode=code, log=str(log))
            if code:
                failures.append({"variant": variant, "gpu": gpu, "returncode": code})
            del running[gpu]
        if queue:
            cards = inventory()
            for gpu in args.gpus:
                if not queue or gpu in running or gpu not in cards:
                    continue
                card = cards[gpu]
                if card["free_mib"] < args.min_free_mib:
                    if gpu not in waiting:
                        emit("waiting_for_memory", gpu=gpu, free_mib=card["free_mib"], queued=list(queue))
                        waiting.add(gpu)
                    continue
                waiting.discard(gpu)
                variant = queue.popleft()
                exp = directories[variant]
                source_exp = source_root / exp.relative_to(root)
                config_file = exp / "config.json"
                config = json.loads(config_file.read_text())
                if config_file.read_bytes() != (source_exp / "config.json").read_bytes():
                    raise ValueError(f"Output configuration differs from source for {variant}")
                seed = config["seed"] if args.config_seeds else args.seed
                relative_log = f"logs/{now()}_uit_gpu{gpu}.log"
                log = exp / relative_log
                command = [
                    sys.executable, "-u", str(source_exp / "scripts/run_scene.py"),
                    "--output", str(exp), "--gpu", "0", "--seed", str(seed),
                    "--epochs", str(args.epochs), "--batch", str(args.batch), "--workers", str(args.workers),
                ]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": card["uuid"], "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                       "PYTHONUNBUFFERED": "1", "UIT_RUN_ID": args.run_id, "UIT_SOURCE_COMMIT": source_commit,
                       "UIT_WORKER_LOG": relative_log, "UIT_PHYSICAL_GPU": str(gpu)}
                with log.open("x") as stream:
                    process = subprocess.Popen(command, cwd=source_root, env=env, stdout=stream,
                                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                running[gpu] = process, variant, log
                emit("launch", variant=variant, seed=seed, gpu=gpu, **card, pid=process.pid,
                     log=str(log), command=command, queued=len(queue))
        if queue or running:
            time.sleep(args.poll_seconds)
    emit("all_finished", jobs=len(directories), failures=failures)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=42)
    seeds.add_argument("--config-seeds", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--min-free-mib", type=int, default=0)
    parser.add_argument("--max-memory-mb", type=int, default=2000, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.repo_root.resolve(strict=True)
    source_root = args.source_root.resolve(strict=True) if args.source_root else root
    if args.source_root and subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=source_root, text=True
    ).strip():
        raise ValueError("A committed, clean source checkout is required")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_root, text=True).strip()
    directories = {v: root / "experiments/uit/appearance" / v for v in args.variants}
    with ExitStack() as locks:
        for directory in directories.values():
            (directory / "logs").mkdir(exist_ok=True)
            lock = locks.enter_context((directory / ".queue_lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return dispatch(args, root, source_root, source, directories)


if __name__ == "__main__":
    raise SystemExit(main())
