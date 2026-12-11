#!/usr/bin/env python3
"""Train one HAP-RD across DA scenes and evaluate each scene with that model."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from statistics import mean

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[5]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from model.publication_rd import architecture_guard, build_publication_model, model_spec, publication_match
from model.teacher import build_appearance_teacher
from scripts.da_publication_scene import SCENES, Frames, data_manifest, frame_key, now, save_json, save_torch, sha


def collect_data(config):
    root = Path(config["training"]["data_root"])
    training_paths, test_scenes = [], {}
    for scene, folder in SCENES.items():
        base = root / folder
        train, videos, fingerprint = data_manifest(base)
        frames, labels = [], []
        for video in videos:
            paths = sorted(video.glob("*.jpg"), key=frame_key)
            values = np.load(video.with_suffix(video.suffix + ".npy"), allow_pickle=False).ravel()
            if len(paths) != len(values) or not np.isin(values, [0, 1]).all():
                raise ValueError(f"Invalid frame labels for {video}")
            frames.extend(paths)
            labels.extend(values.astype(int).tolist())
        if set(labels) != {0, 1}:
            raise ValueError(f"AUROC requires both classes in {scene}")
        expected = config["scenes"][scene]
        observed = {
            "train_frames": len(train), "test_videos": len(videos),
            "test_normal": len(labels) - sum(labels), "test_anomalous": sum(labels),
            "fingerprint": fingerprint,
        }
        if observed != expected:
            raise ValueError(f"{scene}: deployed split {observed} differs from {expected}")
        training_paths.extend(train)
        test_scenes[scene] = (frames, labels)
    return training_paths, test_scenes


def metrics(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-7)
    return {
        "auc_percent": 100 * roc_auc_score(labels, scores),
        "ap_percent": 100 * average_precision_score(labels, scores),
        "f1_max_percent": 100 * float(f1.max()),
        "eer": float(fpr[np.argmin(np.abs(1 - tpr - fpr))]),
    }


@torch.inference_mode()
def evaluate(config, output, test_scenes, transform, teacher, bottleneck, decoder, device):
    variant = config["variant"]
    data_root = Path(config["training"]["data_root"])
    score_file = output / "results/scores.csv"
    temp = score_file.with_suffix(".csv.tmp")
    per_scene, all_labels, all_scores = {}, [], []
    bottleneck.eval()
    decoder.eval()
    evaluation = config["evaluation"]
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("scene", "video", "frame", "label", "anomaly_score"))
        for scene, (paths, labels) in test_scenes.items():
            loader = DataLoader(
                Frames(paths, transform), batch_size=evaluation["batch"], shuffle=False,
                num_workers=evaluation["workers"], pin_memory=True,
            )
            scores = []
            for images in loader:
                taps = teacher(images.to(device, non_blocking=True))["patches"]
                scores.extend(publication_match(taps, decoder(bottleneck(taps)), variant).cpu().tolist())
            if len(scores) != len(labels) or not np.isfinite(scores).all():
                raise ValueError(f"Incomplete or nonfinite scores in {scene}")
            writer.writerows(
                (scene, path.parent.relative_to(data_root).as_posix(), path.name, label, score)
                for path, label, score in zip(paths, labels, scores, strict=True)
            )
            per_scene[scene] = {"frames": len(labels), "positive_frames": sum(labels), **metrics(labels, scores)}
            all_labels.extend(labels)
            all_scores.extend(scores)
            print(json.dumps({"kind": "scene_metrics", "scene": scene, **per_scene[scene]}), flush=True)
    temp.replace(score_file)
    pooled = metrics(all_labels, all_scores)
    return {
        "per_scene": per_scene,
        "macro": {field: mean(row[field] for row in per_scene.values()) for field in pooled},
        "pooled_test_diagnostic": pooled,
        "test_frames": len(all_labels), "test_anomalous": sum(all_labels),
        "scores": "results/scores.csv", "scores_sha256": sha(score_file),
    }


def train_and_evaluate(config, output, identity, resume, device):
    settings = config["training"]
    variant, seed = config["variant"], config["seed"]
    train, test = collect_data(config)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = settings["deterministic"]
    torch.backends.cudnn.benchmark = False
    teacher = build_appearance_teacher(layers=config["model"]["taps"]).to(device).eval()
    if any(parameter.requires_grad for parameter in teacher.parameters()):
        raise RuntimeError("Teacher must be frozen")
    image_size = settings["image_size"]
    transform = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(teacher.img_mean, teacher.img_std)])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        Frames(train, transform), batch_size=settings["batch"], shuffle=True, generator=generator,
        num_workers=settings["workers"], drop_last=settings["drop_last"], pin_memory=True,
    )
    bottleneck, decoder = (module.to(device) for module in build_publication_model(variant, seed))
    guard = architecture_guard(bottleneck, decoder, variant)
    optimizer = torch.optim.AdamW(
        [*bottleneck.parameters(), *decoder.parameters()], lr=settings["max_lr"], weight_decay=settings["weight_decay"]
    )
    epochs = settings["epochs"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=settings["max_lr"], epochs=epochs, steps_per_epoch=len(loader)
    )
    final = output / "ckpt" / f"epoch_{epochs:03d}.pth"
    progress = output / "ckpt/resume.pth"
    start_epoch = 0
    last_loss = None
    if resume:
        existing = [path for path in output.joinpath("ckpt").glob("*.pth")]
        if not existing:
            raise FileNotFoundError("No checkpoint to resume")
        # A milestone can be newer than the rolling checkpoint.
        candidates = [(int(p.stem.split("_")[1]), p) for p in existing if p != progress]
        if progress.exists():
            state = torch.load(progress, map_location="cpu", weights_only=False)
            candidates.append((state["epoch"], progress))
        latest = max(candidates)[1]
        if latest != progress:
            state = torch.load(latest, map_location="cpu", weights_only=False)
        if any(state[key] != value for key, value in identity.items()) or state["guard"] != guard:
            raise ValueError("Checkpoint identity differs from this run")
        bottleneck.load_state_dict(state["bottleneck"], strict=True)
        decoder.load_state_dict(state["decoder"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, last_loss = state["epoch"], state["loss"]
        generator.set_state(state["loader_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        del state
    print(json.dumps({
        "kind": "model_guard", **identity, "guard": guard, "train_frames": len(train),
        "train_steps_per_epoch": len(loader), "steps_total": len(loader) * epochs,
        "gpu": torch.cuda.get_device_name(device), "resumed_epoch": start_epoch,
    }), flush=True)
    tick = time.monotonic()
    for epoch in range(start_epoch + 1, epochs + 1):
        bottleneck.train()
        decoder.train()
        total = 0.
        for step, images in enumerate(loader, 1):
            with torch.no_grad():
                taps = teacher(images.to(device, non_blocking=True))["patches"]
            loss = publication_match(taps, decoder(bottleneck(taps)), variant).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at epoch {epoch}, step {step}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch} step={step}/{len(loader)} loss={total / step:.7f} elapsed_s={time.monotonic()-tick:.1f}", flush=True)
        last_loss = total / len(loader)
        save_torch(output / "ckpt" / f"epoch_{epoch:03d}.pth" if epoch in settings["checkpoint_epochs"] else progress, {
            **identity, "guard": guard, "epoch": epoch, "loss": last_loss,
            "bottleneck": bottleneck.state_dict(), "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(), "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
        })
        save_json(output / "results/status.json", {**identity, "status": "running", "epoch": epoch, "loss": last_loss, "time": now()})
        print(f"epoch={epoch} loss={last_loss:.7f} elapsed_s={time.monotonic()-tick:.1f}", flush=True)
    if not final.is_file():
        raise FileNotFoundError(final)
    final_sha = sha(final)
    save_json(output / "results/status.json", {**identity, "status": "running", "phase": "evaluate", "epoch": epochs, "time": now()})
    result = evaluate(config, output, test, transform, teacher, bottleneck, decoder, device)
    summary = {
        **identity, **result, "checkpoint_epoch": epochs, "checkpoint": final.relative_to(output).as_posix(),
        "checkpoint_sha256": final_sha, "guard": guard, "train_loss": last_loss,
        "train_frames": len(train), "train_steps_per_epoch": len(loader), "finished_at": now(),
    }
    save_json(output / "results/summary.json", summary)
    print(json.dumps({"kind": "summary", **summary}), flush=True)


def run(args):
    output = args.output.resolve(strict=True)
    config_path = output / "config.json"
    if config_path.read_bytes() != (SCRIPT.parents[1] / "config.json").read_bytes():
        raise ValueError("Output config differs from the committed config")
    config = json.loads(config_path.read_text())
    if config["id"] != output.name or config["variant"] != "hap_rd" or config["model"] != model_spec("hap_rd"):
        raise ValueError("Expected the committed DA HAP-RD configuration")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if source != args.source_commit:
        raise ValueError("Unexpected source checkout")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if torch.cuda.device_count() != 1 or config["gpu_model"] not in gpu:
        raise ValueError(f"Expected one visible RTX 5880 Ada GPU, got {gpu}")
    identity = {
        "dataset": config["dataset"], "experiment_id": config["id"], "seed": config["seed"],
        "variant": config["variant"], "run_id": args.run_id, "source_commit": source,
        "split_fingerprints": {scene: spec["fingerprint"] for scene, spec in config["scenes"].items()},
    }
    record_path = output / "record.json"
    record = json.loads(record_path.read_text())
    if record["status"] == "completed" or (output / "results/summary.json").exists():
        raise FileExistsError("Result already exists")
    if args.resume != bool(record["runs"]):
        raise ValueError("Use --resume only for an existing incomplete run")
    if args.resume and (record["runs"][-1]["run_id"], record["source_commit"]) != (args.run_id, source):
        raise ValueError("Resume requires the original run ID and source commit")
    attempt = {
        "run_id": args.run_id, "source_commit": source, "seed": config["seed"], "started_at": now(),
        "ended_at": None, "status": "running", "data_root": config["training"]["data_root"],
        "split_fingerprints": identity["split_fingerprints"], "log": args.log,
        "script": "scripts/run_pooled.py", "command": [sys.executable, *sys.argv],
        "environment": {"gpu": gpu, "cuda": torch.version.cuda, "torch": str(torch.__version__), "python": sys.version},
    }
    record["runs"].append(attempt)
    record.update(status="running", source_commit=source)
    save_json(record_path, record)
    status_path = output / "results/status.json"
    status = {**identity, "status": "running", "phase": "preflight", "time": now()}
    save_json(status_path, status)
    code = 0
    try:
        train_and_evaluate(config, output, identity, args.resume, device)
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc()
        status = {**json.loads(status_path.read_text()), "error": str(error)}
        code = 1
    else:
        status = json.loads(status_path.read_text())
    state = "failed" if code else "completed"
    save_json(status_path, {**status, "status": state, "time": now()})
    attempt.update(status=state, ended_at=now())
    record.update(status=state, result_summary="results/summary.json" if not code else None)
    tracked = sorted((*output.joinpath("logs").glob("*.log"), *output.joinpath("results").glob("*.json"),
                      *output.joinpath("results").glob("*.csv")))
    weights = sorted(output.joinpath("ckpt").glob("*.pth"))
    artifacts = [
        {"path": path.relative_to(output).as_posix(), "producer_script": "scripts/run_pooled.py",
         "run_id": args.run_id, "inputs": ["config.json"], "status": "present",
         "size_bytes": path.stat().st_size, "sha256": sha(path),
         "storage": "local ignored" if path in weights else "git"}
        for path in [*tracked, *weights] if path.is_file()
    ]
    attempt["outputs"] = [item["path"] for item in artifacts]
    save_json(output / "artifacts.json", {"schema_version": 2, "artifacts": artifacts})
    save_json(record_path, record)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with (args.output / ".queue_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
