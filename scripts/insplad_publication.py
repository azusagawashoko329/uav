"""Train and evaluate one InsPLAD asset with the archived publication match."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from model.publication_rd import architecture_guard, build_publication_model, model_spec, publication_match
from model.teacher import build_appearance_teacher
from scripts.da_publication_scene import Frames, now, save_torch
from scripts.insplad_split import OFFICIAL, SEEDS, VARIANTS, atomic_json, read_csv, sha256, write_csv

TRAINING = {
    "epochs": 200, "checkpoint_interval": 10, "batch": 64, "workers": 8, "image_size": 256,
    "optimizer": "AdamW", "max_lr": .0005, "weight_decay": .05, "scheduler": "OneCycleLR",
    "drop_last": True, "deterministic": True,
}
EVALUATION = {"batch": 32, "workers": 4, "checkpoint_epoch": 200, "scoring": "publication_match"}


def load_json(path):
    return json.loads(path.read_text())


def verify_config(config, category):
    if (config["dataset"] != "Ins" or config["variant"] not in VARIANTS or config["seed"] not in SEEDS
            or category not in OFFICIAL or config["model"] != model_spec(config["variant"])
            or config["training"] != TRAINING or config["evaluation"] != EVALUATION):
        raise ValueError("Experiment configuration disagrees with the committed InsPLAD plan")


def manifest_images(data_root, path, file_spec, category, split):
    if sha256(path) != file_spec["sha256"]:
        raise ValueError(f"Frozen {split} manifest changed: {path}")
    rows = read_csv(path)
    images, labels = [], []
    seen = set()
    for row in rows:
        parts = Path(row["image"]).parts
        label = int(row["label"])
        if (len(parts) != 4 or parts[:2] != (category, split) or parts[2] != row["condition"]
                or label != int(parts[2] != "good") or split == "train" and label != 0
                or row["image"] in seen):
            raise ValueError(f"Invalid {split} manifest row: {row['image']}")
        image = (data_root / row["image"]).resolve(strict=True)
        if not image.is_relative_to(data_root / category / split) or image.stat().st_size != int(row["size_bytes"]):
            raise ValueError(f"Dataset file changed: {image}")
        seen.add(row["image"])
        images.append(image)
        labels.append(label)
    return rows, images, labels


def create_models(config, device):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    teacher = build_appearance_teacher(layers=config["model"]["taps"]).to(device).eval()
    if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
        raise RuntimeError("Teacher must be frozen and in evaluation mode")
    transform = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize(teacher.img_mean, teacher.img_std)])
    bottleneck, decoder = (module.to(device) for module in build_publication_model(config["variant"], seed))
    return teacher, bottleneck, decoder, transform


def verify_state(state, identity):
    for key, value in identity.items():
        if state[key] != value:
            raise ValueError(f"Checkpoint identity disagrees with current job: {key}")


def checkpoint_record(path, epoch, experiment, run_id):
    return {"path": path.relative_to(experiment).as_posix(), "epoch": epoch,
            "size_bytes": path.stat().st_size, "sha256": sha256(path), "status": "present",
            "run_id": run_id, "storage": "local ignored; no external backup registered",
            "producer_script": "scripts/insplad_publication.py", "inputs": ["config.json"]}


def save_checkpoint(path, identity, epoch, loss, bottleneck, decoder, optimizer, schedule, generator):
    save_torch(path, {
        **identity, "epoch": epoch, "train_loss": loss, "bottleneck": bottleneck.state_dict(),
        "decoder": decoder.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(), "loader_rng": generator.get_state(),
    })


def restore_checkpoint(state, bottleneck, decoder, optimizer, schedule, generator):
    bottleneck.load_state_dict(state["bottleneck"], strict=True)
    decoder.load_state_dict(state["decoder"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    generator.set_state(state["loader_rng"])


@torch.inference_mode()
def evaluate(teacher, bottleneck, decoder, loader, device, variant):
    bottleneck.eval()
    decoder.eval()
    scores = []
    for images in loader:
        taps = teacher(images.to(device, non_blocking=True))["patches"]
        scores.extend(publication_match(taps, decoder(bottleneck(taps)), variant).cpu().tolist())
    return scores


def run(args):
    experiment, category = args.experiment.resolve(strict=True), args.category
    config = load_json(experiment / "config.json")
    verify_config(config, category)
    source_config = ROOT / experiment.relative_to(args.workspace.resolve()) / "config.json"
    if sha256(source_config) != sha256(experiment / "config.json"):
        raise ValueError("Output workspace configuration differs from the committed source")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != args.source_commit:
        raise ValueError("Wrong source checkout")
    data_root = Path(config["data_root"]).resolve(strict=True)
    split_root = ROOT / config["split"]
    split = load_json(split_root / "audit.json")["categories"][category]
    train_spec, test_spec = [split["files"][name] for name in ("train", "test")]
    _, training_images, _ = manifest_images(data_root, split_root / train_spec["path"], train_spec, category, "train")
    if len(training_images) != split["train"]:
        raise ValueError("Unexpected count in the filtered training split")

    variant, seed = config["variant"], config["seed"]
    identity = {"dataset": "Ins", "experiment_id": experiment.name, "category": category,
                "variant": variant, "seed": seed, "epochs": TRAINING["epochs"],
                "source_commit": args.source_commit, "run_id": args.run_id,
                "train_fingerprint": train_spec["sha256"], "test_fingerprint": test_spec["sha256"]}
    result_dir = experiment / "results" / category
    checkpoint_dir = experiment / "ckpt" / category
    artifact_path = result_dir / "checkpoints.json"
    status_path = result_dir / "status.json"
    metric_path = result_dir / "metrics.json"
    if metric_path.exists():
        raise FileExistsError(f"Completed metric already exists: {metric_path}")

    device = torch.device("cuda:0")
    teacher, bottleneck, decoder, transform = create_models(config, device)
    guard = architecture_guard(bottleneck, decoder, variant)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(Frames(training_images, transform), batch_size=TRAINING["batch"], shuffle=True,
                        generator=generator, num_workers=TRAINING["workers"], pin_memory=True,
                        drop_last=TRAINING["drop_last"])
    optimizer = torch.optim.AdamW(list(bottleneck.parameters()) + list(decoder.parameters()),
                                  lr=TRAINING["max_lr"], weight_decay=TRAINING["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=TRAINING["max_lr"],
                                                    epochs=TRAINING["epochs"], steps_per_epoch=len(loader))

    checkpoint_epochs = range(TRAINING["checkpoint_interval"], TRAINING["epochs"] + 1,
                              TRAINING["checkpoint_interval"])
    checkpoint_paths = {epoch: checkpoint_dir / f"epoch_{epoch:03d}.pth" for epoch in checkpoint_epochs}
    checkpoints = {item["epoch"]: item for item in load_json(artifact_path)["artifacts"]} if artifact_path.exists() else {}
    start_epoch = max((epoch for epoch, path in checkpoint_paths.items() if path.exists()), default=0)
    if start_epoch:
        last = checkpoint_paths[start_epoch]
        known = checkpoints.get(start_epoch)
        if known is not None and known["sha256"] != sha256(last):
            raise ValueError(f"Checkpoint digest mismatch: {last}")
        state = torch.load(last, map_location="cpu", weights_only=False)
        verify_state(state, identity)
        if state["epoch"] != start_epoch:
            raise ValueError(f"Checkpoint epoch differs from filename: {last}")
        restore_checkpoint(state, bottleneck, decoder, optimizer, schedule, generator)
        del state
        if known is None:
            checkpoints[start_epoch] = checkpoint_record(last, start_epoch, experiment, args.run_id)
            atomic_json(artifact_path, {"artifacts": list(checkpoints.values())})

    environment = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device)}
    print(json.dumps({**identity, "guard": guard, "environment": environment,
                      "train_images": len(training_images), "steps_per_epoch": len(loader),
                      "resumed_epoch": start_epoch, "kind": "model_guard"}), flush=True)
    atomic_json(status_path, {**identity, "status": "running", "phase": "train", "epoch": start_epoch, "time": now()})
    started = time.monotonic()
    for epoch in range(start_epoch + 1, TRAINING["epochs"] + 1):
        bottleneck.train()
        decoder.train()
        total = 0.
        for images in loader:
            images = images.to(device, non_blocking=True)
            with torch.no_grad():
                taps = teacher(images)["patches"]
            loss = publication_match(taps, decoder(bottleneck(taps)), variant).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        loss_mean = total / len(loader)
        if epoch in checkpoint_paths:
            path = checkpoint_paths[epoch]
            if path.exists():
                raise FileExistsError(f"Refusing to replace checkpoint: {path}")
            save_checkpoint(path, identity, epoch, loss_mean, bottleneck, decoder, optimizer, schedule, generator)
            checkpoints[epoch] = checkpoint_record(path, epoch, experiment, args.run_id)
            atomic_json(artifact_path, {"artifacts": list(checkpoints.values())})
        atomic_json(status_path, {**identity, "status": "running", "phase": "train", "epoch": epoch,
                                  "loss": loss_mean, "time": now()})
        print(f"epoch={epoch} loss={loss_mean:.8f} elapsed_s={time.monotonic()-started:.1f}", flush=True)

    if set(checkpoints) != set(checkpoint_epochs):
        raise RuntimeError("Missing periodic checkpoint evidence")
    final_epoch = EVALUATION["checkpoint_epoch"]
    final_path = checkpoint_paths[final_epoch]
    final_state = torch.load(final_path, map_location="cpu", weights_only=False)
    verify_state(final_state, identity)
    if final_state["epoch"] != final_epoch:
        raise ValueError("Evaluation must use epoch 200")
    bottleneck.load_state_dict(final_state["bottleneck"], strict=True)
    decoder.load_state_dict(final_state["decoder"], strict=True)
    del final_state
    atomic_json(status_path, {**identity, "status": "running", "phase": "evaluate", "epoch": final_epoch, "time": now()})

    rows, images, labels = manifest_images(data_root, split_root / test_spec["path"], test_spec, category, "test")
    if len(images) != split["test"] or set(labels) != {0, 1}:
        raise ValueError("Evaluation must contain the full official mixed test set")
    test_loader = DataLoader(Frames(images, transform), batch_size=EVALUATION["batch"], shuffle=False,
                             num_workers=EVALUATION["workers"], pin_memory=True)
    scores = evaluate(teacher, bottleneck, decoder, test_loader, device, variant)
    if len(scores) != len(labels) or not all(map(math.isfinite, scores)):
        raise ValueError("Incomplete or nonfinite evaluation scores")
    score_path = result_dir / "scores.csv"
    write_csv(score_path, ("image", "condition", "label", "anomaly_score"),
              ({**{key: row[key] for key in ("image", "condition", "label")}, "anomaly_score": score}
               for row, score in zip(rows, scores, strict=True)))
    fpr, tpr, _ = roc_curve(labels, scores)
    result = {**identity, "guard": guard, "environment": environment, "train_images": len(training_images),
              "test_images": len(images), "positive_images": sum(labels), "checkpoint_epoch": final_epoch,
              "checkpoint": checkpoints[final_epoch]["path"], "checkpoint_sha256": checkpoints[final_epoch]["sha256"],
              "scores_sha256": sha256(score_path), "finished_at": now(),
              "auc_percent": 100 * roc_auc_score(labels, scores),
              "eer": float(fpr[np.argmin(np.abs(1 - tpr - fpr))]),
              "match": "publication_match: batch mean in training, raw per-image score in evaluation"}
    atomic_json(status_path, {**identity, "status": "completed", "phase": "evaluate", "epoch": final_epoch, "time": now()})
    atomic_json(metric_path, result)
    print(json.dumps(result), flush=True)


def main(default_experiment=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=default_experiment, required=default_experiment is None)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--category", choices=OFFICIAL, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    lock_path = args.experiment / "logs" / f"{args.category}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
