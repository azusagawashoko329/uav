"""Record and verify a publication PT-RD UIT seed around the shared V0 runner."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import traceback

from sklearn.metrics import roc_auc_score
import torch

from scripts.insplad_split import atomic_json, sha256
from scripts.uit_appearance_runner import main as run_uit


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def verify_result(exp, config):
    metric = json.loads((exp / "results/uit_matched.json").read_text())
    if metric != json.loads((exp / "results/uit.json").read_text()):
        raise ValueError("UIT metric files differ")
    expected = {
        "seed": config["seed"], "variant": config["variant"], "frames": 147005, "train_frames": 59186,
        "split_fingerprint": config["data_protocol"]["split_fingerprint"],
        "scoring": "matched_group_balanced_top5", "max_steps": 0,
        "trainable_parameters": config["resources"]["expected_trainable_parameters"],
        "checkpoint_epochs": config["training"]["checkpoint_epochs"],
    }
    if any(metric[key] != value for key, value in expected.items()):
        raise ValueError("UIT metric identity differs from the committed protocol")
    for epoch in expected["checkpoint_epochs"]:
        if not (exp / "ckpt" / f"uit_epoch{epoch}.pth").is_file():
            raise FileNotFoundError(f"Missing checkpoint at epoch {epoch}")
    if sha256(exp / metric["checkpoint"]) != metric["checkpoint_sha256"]:
        raise ValueError("Final checkpoint digest differs")
    with (exp / "results/uit_scores.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    labels = [int(row["label"]) for row in rows]
    scores = [float(row["anomaly_score"]) for row in rows]
    if (len(rows) != metric["frames"] or sum(labels) != metric["positive_frames"]
        or len({(row["video"], row["frame"]) for row in rows}) != len(rows)
        or set(labels) != {0, 1} or not all(math.isfinite(score) for score in scores)
        or not math.isclose(100 * roc_auc_score(labels, scores), metric["auc_percent"], abs_tol=1e-9, rel_tol=0)):
        raise ValueError("Saved scores failed UIT validation")
    return metric


def main():
    exp = Path(sys.argv[sys.argv.index("--output") + 1]).resolve(strict=True)
    config = json.loads((exp / "config.json").read_text())
    record_path = exp / "record.json"
    record = json.loads(record_path.read_text())
    if record["runs"] or (exp / "results/uit.json").exists():
        raise FileExistsError(f"An attempt already exists for {exp}")
    run_id = os.environ["UIT_RUN_ID"]
    source = os.environ["UIT_SOURCE_COMMIT"]
    log = os.environ["UIT_WORKER_LOG"]
    attempt = {
        "run_id": run_id, "source_commit": source, "seed": config["seed"], "status": "running",
        "started_at": now(), "ended_at": None, "command": [sys.executable, *sys.argv],
        "data_root": config["training"]["data_root"], "log": log, "script": "scripts/run_scene.py",
        "split_fingerprint": config["data_protocol"]["split_fingerprint"],
        "environment": {"gpu": torch.cuda.get_device_name(0), "physical_gpu": int(os.environ["UIT_PHYSICAL_GPU"]),
                        "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
                        "cuda": torch.version.cuda},
    }
    record.update(status="running", source_commit=source, runs=[attempt])
    atomic_json(record_path, record)
    out = exp / "results"
    out.mkdir(exist_ok=True)
    status = {"run_id": run_id, "seed": config["seed"], "status": "running", "time": now()}
    atomic_json(out / "status.json", status)
    code = 0
    try:
        sys.argv.extend(["--data-root", config["training"]["data_root"]])
        run_uit()
        metric = verify_result(exp, config)
        atomic_json(out / "summary.json", metric)
        record["result_summary"] = "results/summary.json"
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc()
        attempt["error"] = str(error)
        code = 1
    state = "failed" if code else "completed"
    atomic_json(out / "status.json", {**status, "status": state, "time": now()})
    paths = [exp / log, *sorted(out.glob("*.json")), *sorted(out.glob("*.csv")),
             *sorted((exp / "ckpt").glob("*.pth"))]
    artifacts = [
        {"path": path.relative_to(exp).as_posix(), "run_id": run_id,
         "producer_script": "scripts/run_scene.py", "inputs": ["config.json"],
         "status": "present", "size_bytes": path.stat().st_size, "sha256": sha256(path),
         "storage": "local ignored" if path.suffix in {".pth", ".csv"} else "git"}
        for path in paths if path.is_file()
    ]
    atomic_json(exp / "artifacts.json", {"schema_version": 2, "artifacts": artifacts})
    attempt.update(status=state, ended_at=now(), outputs=[item["path"] for item in artifacts])
    record["status"] = state
    atomic_json(record_path, record)
    return code
