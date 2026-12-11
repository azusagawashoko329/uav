#!/usr/bin/env python3
"""Use the upstream Dinomaly2 2D trainer once per official DA scene."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import traceback
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[5]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import roc_curve
from scripts.da_publication_scene import SCENES, data_manifest, frame_key, now, save_json, save_torch, sha


def revision(root):
    return subprocess.check_output(["git", "-c", f"safe.directory={root}", "rev-parse", "HEAD"],
                                   cwd=root, text=True).strip()


def dataset_factory(original, root, scene, expected):
    class TrainingDataset(original):
        def __getitem__(self, index):
            return super().__getitem__(index)[:2]

    def create(item, transform):
        if item != scene:
            raise ValueError(f"Expected one scene, got {item}")
        base = root / SCENES[scene]
        train_paths, videos, fingerprint = data_manifest(base)
        train = TrainingDataset(base, transform, "train")
        test = original(base, transform, "test")
        labels_by_frame = {
            path: int(label)
            for video in videos
            for path, label in zip(
                sorted(video.glob("*.jpg"), key=frame_key),
                np.load(str(video) + ".npy", allow_pickle=False).ravel(), strict=True,
            )
        }
        if len(train) != len(train_paths) or set(map(Path, train.img_paths)) != set(train_paths):
            raise ValueError(f"{scene}: training inventory differs")
        if len(test) != len(labels_by_frame) or dict(zip(map(Path, test.img_paths), test.labels, strict=True)) != labels_by_frame:
            raise ValueError(f"{scene}: test frame keys or labels differ")
        observed = {
            "train_frames": len(train), "test_videos": len(videos),
            "test_normal": test.labels.count(0), "test_anomalous": test.labels.count(1),
            "fingerprint": fingerprint,
        }
        if observed != expected:
            raise ValueError(f"{scene}: split differs from the committed configuration")
        print(json.dumps({"scene": scene, "kind": "split_verified", **observed}), flush=True)
        return train, test

    return create


def evaluate(upstream_evaluate, model, loader, device, step, scene, output, root, scoring, run_id):
    values, labels, scores = upstream_evaluate(
        model, loader, device, max_ratio=scoring["max_ratio"], resize_mask=scoring["resize_mask"],
        return_frame_scores=True,
    )
    if len(labels) != len(loader.dataset) or set(labels) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError(f"Incomplete or nonfinite test output for {scene}")
    if not np.array_equal(labels, loader.dataset.labels):
        raise ValueError(f"Test order changed for {scene}")
    fpr, tpr, _ = roc_curve(labels, scores)
    metrics = dict(zip(("auc_percent", "ap_percent", "f1_max_percent"), (100 * v for v in values), strict=True))
    metrics["eer"] = float(fpr[np.argmin(np.abs(1 - tpr - fpr))])
    checkpoint = output / "ckpt" / f"{scene}_step_{step:05d}.pth"
    save_torch(checkpoint, {
        "run_id": run_id, "scene": scene, "step": step,
        "bottleneck": model.bottleneck.state_dict(), "decoder": model.decoder.state_dict(),
    })
    result = output / "results"
    scores_path = result / f"{scene}_step_{step:05d}_scores.csv"
    temp = scores_path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("video", "frame", "label", "anomaly_score"))
        for frame, label, score in zip(loader.dataset.img_paths, labels, scores, strict=True):
            path = Path(frame)
            writer.writerow((path.parent.relative_to(root / SCENES[scene]), path.name, int(label), float(score)))
    temp.replace(scores_path)
    save_json(result / f"{scene}_step_{step:05d}.json", {
        "run_id": run_id, "scene": scene, "step": step,
        "test_frames": len(labels), "test_anomalous": int(sum(labels)), **metrics,
        "checkpoint": checkpoint.relative_to(output).as_posix(), "checkpoint_sha256": sha(checkpoint),
        "scores": scores_path.relative_to(output).as_posix(), "scores_sha256": sha(scores_path),
    })
    return values


def run(args):
    output = args.output.resolve(strict=True)
    config_path = output / "config.json"
    if config_path.read_bytes() != (SCRIPT.parents[1] / "config.json").read_bytes():
        raise ValueError("Output configuration differs from the committed source")
    config = json.loads(config_path.read_text())
    if output.name != config["id"] or revision(ROOT) != args.source_commit:
        raise ValueError("Unexpected source checkout or output directory")
    upstream = Path(config["upstream"]["path"])
    if revision(upstream) != config["upstream"]["adapter_commit"]:
        raise ValueError("Unexpected Dinomaly2 checkout")
    weights = upstream / config["upstream"]["weights"]
    if sha(weights) != config["upstream"]["weights_sha256"]:
        raise ValueError("Pretrained DINOv2 checkpoint digest differs")
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device to the worker")

    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    import dinomaly_2D as original
    from dataset import DroneAnomalyDataset
    from utils import evaluation_batch_noseg

    original.device = device
    original.print_fn = lambda message: print(message, flush=True)
    data_root = Path(config["data_root"])
    budget = config["scene_update_budget"]
    if set(budget) != set(config["scene_order"]) or any(steps <= 100 for steps in budget.values()):
        raise ValueError("Invalid scene iteration budget")
    if sum(budget.values()) != config["upstream_args"]["total_iters"]:
        raise ValueError("The scene budgets must sum to the DA paper budget")
    record_path = output / "record.json"
    record = json.loads(record_path.read_text())
    if record["runs"]:
        raise FileExistsError("This experiment already has an attempt")
    attempt = {
        "status": "running", "started_at": now(), "ended_at": None,
        "run_id": args.run_id, "source_commit": args.source_commit,
        "upstream_adapter_commit": config["upstream"]["adapter_commit"],
        "seed": config["seed"], "command": [sys.executable, *sys.argv],
        "script": "scripts/run_da_scenes.py", "log": args.log, "data_root": str(data_root),
        "split_fingerprints": {scene: spec["fingerprint"] for scene, spec in config["scenes"].items()},
        "environment": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(device), "python": sys.version},
    }
    record["runs"].append(attempt)
    record.update(status="running", source_commit=args.source_commit)
    save_json(record_path, record)
    results = output / "results"
    status = results / "status.json"
    rows = {}
    scene = None
    code = 0
    try:
        for scene in config["scene_order"]:
            scene_args = {**config["upstream_args"], "total_iters": budget[scene]}
            training = SimpleNamespace(data_path=str(data_root), **scene_args)
            print(json.dumps({"kind": "scene_start", "scene": scene, "total_iters": training.total_iters}), flush=True)
            save_json(status, {"status": "running", "scene": scene, "run_id": args.run_id,
                               "completed": list(rows), "scene_total_iters": budget[scene], "time": now()})

            def score_scene(model, loader, device, step):
                return evaluate(evaluation_batch_noseg, model, loader, device, step, scene, output,
                                data_root, config["evaluation"], args.run_id)

            original.train([scene], training, dataset_factory=dataset_factory(
                DroneAnomalyDataset, data_root, scene, config["scenes"][scene]), image_evaluator=score_scene)
            rows[scene] = json.loads((results / f"{scene}_step_{training.total_iters:05d}.json").read_text())
            torch.cuda.empty_cache()
        fields = ("auc_percent", "ap_percent", "f1_max_percent", "eer")
        summary = {
            "run_id": args.run_id, "source_commit": args.source_commit, "seed": config["seed"],
            "total_optimizer_updates": sum(budget.values()), "scene_update_budget": budget,
            "per_scene": rows, "macro": {key: mean(row[key] for row in rows.values()) for key in fields},
            "finished_at": now(),
        }
        save_json(results / "summary.json", summary)
        print(json.dumps(summary), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        code = 1
        attempt["error"] = str(error)
        traceback.print_exc()
    state = "failed" if code else "completed"
    save_json(status, {"status": state, "scene": scene, "run_id": args.run_id,
                       "completed": list(rows), "time": now()})
    paths = sorted([*(output / "logs").glob("*.log"), *results.glob("*.json"), *results.glob("*.csv"),
                    *(output / "ckpt").glob("*.pth")])
    entries = [
        {"path": p.relative_to(output).as_posix(), "producer_script": "scripts/run_da_scenes.py",
         "run_id": args.run_id, "inputs": ["config.json", "scripts/upstream_da_hooks.patch"],
         "status": "present", "size_bytes": p.stat().st_size, "sha256": sha(p),
         "storage": "local ignored" if p.suffix == ".pth" else "git"} for p in paths
    ]
    save_json(output / "artifacts.json", {"schema_version": 2, "artifacts": entries})
    attempt.update(status=state, ended_at=now(), outputs=[entry["path"] for entry in entries])
    record.update(status=state, result_summary="results/summary.json" if not code else None)
    save_json(record_path, record)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    with (args.output / ".queue_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
