"""Run the committed InsPLAD matrix with one worker per configured GPU."""
from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score

from scripts.insplad_publication import TRAINING, load_json, now, verify_config
from scripts.insplad_split import OFFICIAL, SEEDS, VARIANTS, atomic_json, read_csv, sha256, write_csv

MIN_FREE_MIB = 18000
MAX_ATTEMPTS = 2


@dataclass
class Worker:
    process: subprocess.Popen
    job: dict
    attempt: dict


def git(*args, root=ROOT):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def gpu_inventory():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.free",
                                  "--format=csv,noheader,nounits"], text=True)
    return {int(index): {"uuid": uuid, "name": name, "free_mib": int(free)}
            for index, uuid, name, free in (map(str.strip, row) for row in csv.reader(raw.splitlines()))}


def artifact(path, directory, run_id, producer):
    return {"path": path.relative_to(directory).as_posix(), "run_id": run_id, "status": "present",
            "size_bytes": path.stat().st_size, "sha256": sha256(path), "storage": "git",
            "producer_script": producer, "inputs": ["config.json"]}


def verified_result(experiment, category, config, split_root, audit, source, run_id):
    directory = experiment / "results" / category
    result = load_json(directory / "metrics.json")
    score_file = directory / "scores.csv"
    scores = read_csv(score_file)
    test = audit["categories"][category]["files"]["test"]
    reference = read_csv(split_root / test["path"])
    fields = ("image", "condition", "label")
    if ([tuple(row[field] for field in fields) for row in scores] !=
            [tuple(row[field] for field in fields) for row in reference]):
        raise ValueError(f"Scored test inventory differs: {score_file}")
    if ((result["category"], result["variant"], result["seed"], result["source_commit"], result["run_id"],
         result["checkpoint_epoch"], result["test_fingerprint"], result["scores_sha256"]) !=
            (category, config["variant"], config["seed"], source, run_id, TRAINING["epochs"],
             test["sha256"], sha256(score_file))):
        raise ValueError(f"Metric identity differs: {directory}")
    auc = roc_auc_score([int(row["label"]) for row in scores], [float(row["anomaly_score"]) for row in scores]) * 100
    if not math.isclose(auc, result["auc_percent"], rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Recomputed AUROC differs: {score_file}")
    checkpoints = load_json(directory / "checkpoints.json")["artifacts"]
    interval = TRAINING["checkpoint_interval"]
    if [item["epoch"] for item in checkpoints] != list(range(interval, TRAINING["epochs"] + 1, interval)):
        raise ValueError(f"Periodic checkpoint ledger is incomplete: {directory}")
    for item in checkpoints:
        if (experiment / item["path"]).stat().st_size != item["size_bytes"]:
            raise ValueError(f"Checkpoint size differs: {item['path']}")
    final = checkpoints[-1]
    if final["sha256"] != result["checkpoint_sha256"] or final["path"] != result["checkpoint"]:
        raise ValueError(f"Final checkpoint identity differs: {directory}")
    return result, checkpoints


class Scheduler:
    def __init__(self, args):
        self.workspace = args.workspace.resolve(strict=True)
        self.scheduler_source = git("rev-parse", "HEAD")
        if git("status", "--porcelain"):
            raise RuntimeError("InsPLAD requires a clean committed source checkout")
        self.worker_root = args.worker_source.resolve(strict=True) if args.worker_source else ROOT
        self.source = git("rev-parse", "HEAD", root=self.worker_root)
        if args.worker_source and git("status", "--porcelain", root=self.worker_root):
            raise RuntimeError("Continuation requires a clean original worker checkout")
        self.plan = load_json(ROOT / args.plan)
        self.split_root = self.worker_root / self.plan["split"]
        self.audit = load_json(self.split_root / "audit.json")
        self.run_id = args.run_id
        self.directory = self.workspace / "experiments/Ins/runs" / args.run_id
        self.events_path = self.directory / "scheduler.jsonl"
        self.seed = args.continue_seed
        self.scope_path = self.directory / "queue_scope.json"
        self.inventory = gpu_inventory()
        self.slots = self.plan["gpus"]
        if len(set(self.slots)) != 2 or any(gpu not in self.inventory for gpu in self.slots):
            raise ValueError("Two distinct physical GPUs must be available")
        self.configs = {}
        for relative in self.plan["experiments"]:
            expected = self.worker_root / relative / "config.json"
            actual = self.workspace / relative / "config.json"
            if sha256(expected) != sha256(actual):
                raise ValueError(f"Workspace configuration differs: {actual}")
            config = load_json(expected)
            verify_config(config, next(iter(OFFICIAL)))
            if config["split"] != self.plan["split"] or config["data_root"] != self.audit["data_root"]:
                raise ValueError(f"Wrong split configuration: {actual}")
            self.configs[relative] = config
        if {(c["variant"], c["seed"]) for c in self.configs.values()} != {
                (variant, seed) for variant in VARIANTS for seed in SEEDS} or len(self.configs) != 9:
            raise ValueError("Expected all nine model/seed combinations")
        for split in self.audit["categories"].values():
            for item in split["files"].values():
                if sha256(self.split_root / item["path"]) != item["sha256"]:
                    raise ValueError(f"Frozen split file changed: {item['path']}")
        self.manifest_jobs = [
            {"experiment": relative, "category": category}
            for category in sorted(OFFICIAL, key=lambda name: -self.audit["categories"][name]["train"])
            for relative in self.configs
        ]
        if self.seed is not None:
            self.configs = {path: config for path, config in self.configs.items() if config["seed"] == self.seed}
        self.jobs = [job for job in self.manifest_jobs if job["experiment"] in self.configs]
        self.pending = deque()
        self.completed = {}
        self.failed = {}
        self.workers = {}

    def event(self, kind, **values):
        event = {"time": now(), "run_id": self.run_id, "kind": kind, **values}
        line = json.dumps(event, ensure_ascii=False)
        with self.events_path.open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)

    def check(self, job):
        relative, category = job["experiment"], job["category"]
        return verified_result(self.workspace / relative, category, self.configs[relative],
                               self.split_root, self.audit, self.source, self.run_id)

    def start(self, argv):
        pool_lock = self.workspace / "experiments/Ins/.publication_scheduler.lock"
        with pool_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.directory.mkdir(parents=True, exist_ok=True)
            manifest_path = self.directory / "run_manifest.json"
            manifest = {"run_id": self.run_id, "source_commit": self.source, "jobs": self.manifest_jobs,
                        "split": self.plan["split"], "gpu_slots": self.slots}
            if self.seed is not None and not manifest_path.exists():
                raise ValueError("A seed restriction can only continue an existing run")
            if manifest_path.exists() and load_json(manifest_path) != manifest:
                raise ValueError("Attempt to reuse a run ID with a different plan")
            if not manifest_path.exists():
                atomic_json(manifest_path, manifest)
            scope = {"run_id": self.run_id, "retained_seed": self.seed, "jobs": self.jobs}
            if self.scope_path.exists() and load_json(self.scope_path) != scope:
                raise ValueError("Attempt to change the active scope of a restricted run")
            if self.seed is not None:
                atomic_json(self.scope_path, scope)
                self.event("continue_seed", retained_seed=self.seed, jobs=len(self.jobs),
                           scheduler_source_commit=self.scheduler_source, worker_source_commit=self.source)
            for relative, config in self.configs.items():
                exp = self.workspace / relative
                record = load_json(exp / "record.json")
                if not record["runs"]:
                    record["runs"].append({
                        "run_id": self.run_id, "source_commit": self.source, "seed": config["seed"],
                        "status": "running", "started_at": now(), "ended_at": None,
                        "data_root": config["data_root"], "split": config["split"],
                        "log": self.events_path.relative_to(self.workspace).as_posix(),
                        "command": [sys.executable, *argv], "scene_jobs": [],
                        "script": "scripts/insplad_scheduler.py", "environment": {"gpus": self.inventory},
                    })
                run = record["runs"][-1]
                if (run["run_id"], run["source_commit"]) != (self.run_id, self.source):
                    raise ValueError(f"Experiment already belongs to another run: {exp}")
                record.update(status="running", source_commit=self.source)
                run.update(status="running", ended_at=None)
                atomic_json(exp / "record.json", record)
            self.event("start", pid=os.getpid(), sid=os.getsid(0), jobs=len(self.jobs),
                       gpus=self.inventory, source_commit=self.source)
            for job in self.jobs:
                exp = self.workspace / job["experiment"]
                metric = exp / "results" / job["category"] / "metrics.json"
                if metric.exists():
                    self.register(job, self.check(job))
                else:
                    self.pending.append((job, 0))
            return self.loop()

    def launch(self, gpu, job, retries):
        relative, category = job["experiment"], job["category"]
        exp = self.workspace / relative
        logs = exp / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        number = len(list(logs.glob(f"{category}.*.log"))) + 1
        log = logs / f"{category}.{number:02d}.log"
        command = [sys.executable, "-u", str(self.worker_root / relative / "scripts/run_category.py"),
                   "--workspace", str(self.workspace), "--experiment", str(exp), "--category", category,
                   "--run-id", self.run_id, "--source-commit", self.source]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": self.inventory[gpu]["uuid"], "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        with log.open("xb") as file:
            process = subprocess.Popen(command, cwd=self.worker_root, env=env, stdin=subprocess.DEVNULL,
                                       stdout=file, stderr=subprocess.STDOUT)
        attempt = {"category": category, "started_at": now(), "pid": process.pid, "gpu": gpu,
                   "gpu_uuid": self.inventory[gpu]["uuid"], "log": log.relative_to(exp).as_posix(),
                   "command": command, "retry": retries}
        self.workers[gpu] = Worker(process, job, attempt)
        self.event("launch", **job, **{k: v for k, v in attempt.items() if k != "category"},
                   queued=len(self.pending))

    def register(self, job, verified):
        relative, category = job["experiment"], job["category"]
        self.completed[relative, category] = verified[0]
        exp = self.workspace / relative
        index = load_json(exp / "artifacts.json")
        artifacts = {entry["path"]: entry for entry in index["artifacts"]}
        directory = exp / "results" / category
        for entry in [*verified[1], *(artifact(path, exp, self.run_id, "scripts/insplad_publication.py")
                                      for path in sorted(directory.iterdir()) if path.is_file())]:
            artifacts[entry["path"]] = entry
        index["artifacts"] = list(artifacts.values())
        atomic_json(exp / "artifacts.json", index)

    def finish(self, gpu, worker, rc):
        job, attempt = worker.job, worker.attempt
        relative, category = job["experiment"], job["category"]
        exp = self.workspace / relative
        error = None
        if rc == 0:
            try:
                self.register(job, self.check(job))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                error = str(exc)
        else:
            error = f"worker exited {rc}"
        attempt.update(ended_at=now(), status="failed" if error else "completed", returncode=rc)
        if error:
            attempt["error"] = error
            retries = attempt["retry"] + 1
            if retries < MAX_ATTEMPTS:
                self.pending.append((job, retries))
            else:
                self.failed[relative, category] = error
            status = exp / "results" / category / "status.json"
            prior = load_json(status) if status.exists() else {}
            atomic_json(status, {**prior, "status": "failed", "time": now(), "error": error})
            ledger = status.with_name("checkpoints.json")
            index_path = exp / "artifacts.json"
            index = load_json(index_path)
            entries = {item["path"]: item for item in index["artifacts"]}
            for item in load_json(ledger)["artifacts"] if ledger.exists() else []:
                entries[item["path"]] = item
            index["artifacts"] = list(entries.values())
            atomic_json(index_path, index)
        record_path = exp / "record.json"
        record = load_json(record_path)
        record["runs"][-1]["scene_jobs"].append(attempt)
        atomic_json(record_path, record)
        self.event("finish", **job, gpu=gpu, pid=attempt["pid"], status=attempt["status"],
                   returncode=rc, error=error, queued=len(self.pending))

    def loop(self):
        waiting = set()
        while self.pending or self.workers:
            for gpu, worker in list(self.workers.items()):
                rc = worker.process.poll()
                if rc is not None:
                    del self.workers[gpu]
                    self.finish(gpu, worker, rc)
            if self.pending:
                available = gpu_inventory()
                for gpu in self.slots:
                    if not self.pending or gpu in self.workers:
                        continue
                    if available[gpu]["free_mib"] < MIN_FREE_MIB:
                        if gpu not in waiting:
                            self.event("waiting_for_memory", gpu=gpu, free_mib=available[gpu]["free_mib"])
                            waiting.add(gpu)
                        continue
                    waiting.discard(gpu)
                    self.launch(gpu, *self.pending.popleft())
            if self.pending or self.workers:
                time.sleep(5)
        return self.summarize()

    def summarize(self):
        results = []
        for relative, config in self.configs.items():
            exp = self.workspace / relative
            metrics = {cat: self.completed[relative, cat] for cat in OFFICIAL if (relative, cat) in self.completed}
            record_path = exp / "record.json"
            record = load_json(record_path)
            status = "completed" if len(metrics) == len(OFFICIAL) else "failed"
            record["status"] = status
            record["runs"][-1].update(status=status, ended_at=now())
            index_path = exp / "artifacts.json"
            index = load_json(index_path)
            entries = {item["path"]: item for item in index["artifacts"]}
            for log in sorted((exp / "logs").glob("*.log")):
                entry = artifact(log, exp, self.run_id, "scripts/insplad_publication.py")
                entries[entry["path"]] = entry
            if status == "completed":
                summary = {"variant": config["variant"], "seed": config["seed"], "per_category": {
                           cat: {field: result[field] for field in ("auc_percent", "eer")}
                           for cat, result in metrics.items()},
                           "macro_auc_percent": mean(result["auc_percent"] for result in metrics.values()),
                           "macro_eer": mean(result["eer"] for result in metrics.values())}
                path = exp / "results/summary.json"
                atomic_json(path, summary)
                entry = artifact(path, exp, self.run_id, "scripts/insplad_scheduler.py")
                entries[entry["path"]] = entry
                record["result_summary"] = "results/summary.json"
                results.append(summary)
            index["artifacts"] = list(entries.values())
            atomic_json(index_path, index)
            atomic_json(record_path, record)

        summary = {"status": "failed" if self.failed else "completed", "jobs": len(self.jobs),
                   "completed": len(self.completed), "per_seed": results,
                   "failed": [{"experiment": exp, "category": cat, "error": error}
                              for (exp, cat), error in self.failed.items()]}
        if not self.failed:
            summary["methods"] = {}
            for variant, method in VARIANTS.items():
                rows = [result for result in results if result["variant"] == variant]
                auc = [result["macro_auc_percent"] for result in rows]
                eer = [result["macro_eer"] for result in rows]
                summary["methods"][method] = {
                    "mean_auc_percent": mean(auc), "sd_auc_pp": stdev(auc) if len(auc) > 1 else None,
                    "mean_eer": mean(eer), "sd_eer": stdev(eer) if len(eer) > 1 else None,
                }
        if self.seed is not None:
            summary["retained_seed"] = self.seed
        atomic_json(self.directory / "summary.json", summary)
        write_csv(self.directory / "category_metrics.csv",
                  ("experiment", "category", "variant", "seed", "auc_percent", "eer", "test_images"),
                  ({"experiment": exp, "category": cat, **{field: result[field] for field in
                   ("variant", "seed", "auc_percent", "eer", "test_images")}}
                   for (exp, cat), result in sorted(self.completed.items())))
        self.event("all_finished", completed=len(self.completed), failed=len(self.failed))
        return int(bool(self.failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--continue-seed", type=int, choices=SEEDS)
    parser.add_argument("--worker-source", type=Path)
    args = parser.parse_args()
    if (args.continue_seed is None) != (args.worker_source is None):
        parser.error("--continue-seed and --worker-source must be provided together")
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("Invalid run ID")
    return Scheduler(args).start(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
