"""Compare fixed image scores on an existing InsPLAD checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts.insplad_publication import (
    EVALUATION, Frames, atomic_json, create_models, load_json, manifest_images,
    now, read_csv, sha256, verify_config, verify_state, write_csv,
)
from model.publication_rd import publication_match


def rdpp_score(taps, reconstructed, image_size, sigma):
    image_maps = np.zeros((taps[0].shape[0], image_size, image_size), dtype=np.float64)
    for teacher, student in zip(taps, reconstructed, strict=True):
        distance = 1 - F.cosine_similarity(teacher, student, dim=-1)
        grid_size = int(distance.shape[1] ** .5)
        feature_map = distance.reshape(-1, 1, grid_size, grid_size)
        upsampled = F.interpolate(
            feature_map, size=(image_size, image_size), mode="bilinear", align_corners=True
        )
        image_maps += upsampled[:, 0].cpu().numpy()
    smoothed = gaussian_filter(image_maps, sigma=(0, sigma, sigma))
    return smoothed.max(axis=(1, 2))


@torch.inference_mode()
def score(loader, model, variant, image_size, sigma, device):
    teacher, bottleneck, decoder = (module.eval() for module in model)
    match_scores, map_scores = [], []
    for batch_number, images in enumerate(loader, 1):
        taps = teacher(images.to(device, non_blocking=True))["patches"]
        reconstructed = decoder(bottleneck(taps))
        match_scores.extend(publication_match(taps, reconstructed, variant).cpu().tolist())
        map_scores.extend(rdpp_score(taps, reconstructed, image_size, sigma).tolist())
        if batch_number == 1 or batch_number % 10 == 0 or batch_number == len(loader):
            print(f"batch={batch_number}/{len(loader)}", flush=True)
    return np.asarray(match_scores), np.asarray(map_scores)


def evaluate(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "auroc_percent": 100 * roc_auc_score(labels, scores),
        "ap_percent": 100 * average_precision_score(labels, scores),
        "recall_at_fpr_05": float(tpr[fpr <= .05].max()),
    }


def main(experiment, source_root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-workspace", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    config = load_json(experiment / "config.json")
    training = args.input_workspace / config["training_experiment"]
    training_config = load_json(training / "config.json")
    category = config["category"]
    verify_config(training_config, category)
    result_dir = training / "results" / category
    original = load_json(result_dir / "metrics.json")
    original_csv = result_dir / "scores.csv"
    checkpoint = training / original["checkpoint"]
    if (original["checkpoint_epoch"] != config["epoch"]
        or original["variant"] != config["variant"] or original["seed"] != config["seed"]
        or sha256(checkpoint) != original["checkpoint_sha256"]
        or sha256(original_csv) != original["scores_sha256"]):
        raise ValueError("The recorded final checkpoint and baseline scores must match the fixed experiment")
    results = experiment / "results"
    results.mkdir(exist_ok=True)
    if any(results.iterdir()):
        raise FileExistsError(f"Existing results in {results}")
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
    ).strip()
    started = now()
    split_root = source_root / training_config["split"]
    spec = load_json(split_root / "audit.json")["categories"][category]["files"]["test"]
    if spec["sha256"] != original["test_fingerprint"]:
        raise ValueError("The test manifest differs from the training experiment's test manifest")
    rows, images, labels = manifest_images(
        Path(training_config["data_root"]).resolve(), split_root / spec["path"], spec, category, "test"
    )
    archived = read_csv(original_csv)
    fields = ("image", "condition", "label")
    if ([tuple(row[key] for key in fields) for row in rows]
        != [tuple(row[key] for key in fields) for row in archived]):
        raise ValueError("The test images or labels differ from the original evaluation")

    device = torch.device("cuda:0")
    teacher, bottleneck, decoder, transform = create_models(training_config, device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = (
        "dataset", "experiment_id", "category", "variant", "seed", "epochs",
        "source_commit", "run_id", "train_fingerprint", "test_fingerprint",
    )
    verify_state(state, {**{key: original[key] for key in identity}, "epoch": config["epoch"]})
    bottleneck.load_state_dict(state["bottleneck"], strict=True)
    decoder.load_state_dict(state["decoder"], strict=True)
    del state
    loader = DataLoader(
        Frames(images, transform), batch_size=EVALUATION["batch"], shuffle=False,
        num_workers=EVALUATION["workers"], pin_memory=True,
    )
    print(f"start={started} source={source_commit} checkpoint={checkpoint}", flush=True)
    match, rdpp = score(
        loader, (teacher, bottleneck, decoder), config["variant"],
        training_config["training"]["image_size"], config["gaussian_sigma_px"], device,
    )
    baseline = np.asarray([float(row["anomaly_score"]) for row in archived])
    if (not np.isfinite(rdpp).all()
        or not np.allclose(match, baseline, rtol=0, atol=config["baseline_tolerance"])):
        raise ValueError("Nonfinite RD++ scores or original match scores failed reproduction")
    metrics = {
        "run_id": args.run_id, "source_commit": source_commit, "started_at": started,
        "finished_at": now(), "category": category, "variant": config["variant"],
        "seed": config["seed"], "checkpoint_epoch": config["epoch"],
        "checkpoint_sha256": original["checkpoint_sha256"],
        "original_run_id": original["run_id"], "training_source_commit": original["source_commit"],
        "test_fingerprint": spec["sha256"], "test_images": len(labels), "positive_images": sum(labels),
        "archived_match_auroc_percent": original["auc_percent"],
        "baseline_max_absolute_score_delta": float(np.abs(match - baseline).max()),
        "match": evaluate(labels, match), "rdpp_map_peak": evaluate(labels, rdpp),
        "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "command": [sys.executable, *sys.argv],
    }
    write_csv(
        results / "scores.csv", (*fields, "match_score", "rdpp_map_peak_score"),
        ({**{key: row[key] for key in fields}, "match_score": a, "rdpp_map_peak_score": b}
         for row, a, b in zip(rows, match, rdpp, strict=True)),
    )
    atomic_json(results / "metrics.json", metrics)
    print(metrics, flush=True)
