"""Render publication-model reconstruction heatmaps from the DA test split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.da_publication_scene import Frames, frame_key, save_json, sha
from model.publication_rd import build_publication_model, model_spec, publication_match
from model.teacher import build_appearance_teacher


def read_test_frames(scene_dir, score_file, expected_count):
    with score_file.open(newline="") as f:
        scores = {
            Path(row["video"]) / row["frame"]: (int(row["label"]), float(row["anomaly_score"]))
            for row in csv.DictReader(f)
        }

    paths, labels, expected_scores = [], [], []
    fingerprint = hashlib.sha256()
    videos = sorted(p for p in scene_dir.glob("sequence*/test/*") if p.is_dir())
    for video in videos:
        label_path = video.with_suffix(".npy")
        frames = sorted(video.glob("*.jpg"), key=frame_key)
        truth = np.load(label_path, allow_pickle=False).astype(int).ravel()
        if len(frames) != len(truth) or not frames or not set(truth).issubset({0, 1}):
            raise ValueError(f"Invalid test frames or labels in {video}")
        fingerprint.update(f"{label_path.relative_to(scene_dir)}:{sha(label_path)}\n".encode())
        for path, label in zip(frames, truth, strict=True):
            relative = path.relative_to(scene_dir)
            expected_label, expected_score = scores.pop(relative)
            if label != expected_label:
                raise ValueError(f"Ground truth disagrees with recorded evaluation at {path}")
            fingerprint.update(f"{relative}:{path.stat().st_size}\n".encode())
            paths.append(path)
            labels.append(int(label))
            expected_scores.append(expected_score)

    if len(paths) != expected_count or scores:
        raise ValueError(f"Test split disagrees with the recorded evaluation in {scene_dir}")
    return paths, labels, np.asarray(expected_scores), fingerprint.hexdigest()


@torch.inference_mode()
def infer(paths, state, variant, seed, settings, device):
    spec = model_spec(variant)
    teacher = build_appearance_teacher(layers=spec["taps"]).to(device).eval()
    bottleneck, decoder = build_publication_model(variant, seed)
    bottleneck.load_state_dict(state["ocbe_state_dict"], strict=True)
    decoder.load_state_dict(state["student_state_dict"], strict=True)
    bottleneck = bottleneck.to(device).eval()
    decoder = decoder.to(device).eval()
    transform = T.Compose([
        T.Resize((256, 256)), T.ToTensor(), T.Normalize(teacher.img_mean, teacher.img_std)
    ])
    loader = DataLoader(
        Frames(paths, transform), batch_size=settings["batch_size"], shuffle=False,
        num_workers=settings["loader_workers"], pin_memory=True,
    )
    heat_batches, score_batches = [], []
    for index, batch in enumerate(loader):
        taps = teacher(batch.to(device, non_blocking=True))["patches"]
        reconstructions = decoder(bottleneck(taps))
        patch_errors = torch.stack([
            1 - torch.nn.functional.cosine_similarity(tap, reconstruction, dim=-1)
            for tap, reconstruction in zip(taps, reconstructions, strict=True)
        ], dim=1)
        if len(spec["taps"]) == 4:
            heat = patch_errors.mean(1)
        else:
            groups = patch_errors.reshape(len(batch), 4, 3, -1)
            heat = ((1 - spec["alpha"]) * groups.mean(2) + spec["alpha"] * groups.amax(2)).mean(1)
        heat_batches.append(heat.reshape(len(batch), 16, 16).cpu().numpy())
        score_batches.append(publication_match(taps, reconstructions, variant).cpu().numpy())
        if (index + 1) % 50 == 0:
            print(f"inference {min((index + 1) * settings['batch_size'], len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(heat_batches), np.concatenate(score_batches)


def smooth_patch_map(heat):
    return cv2.GaussianBlur(heat, (3, 3), 0.8)


def render(frame, heat, label, score, scene, color_limits, settings):
    image = cv2.imread(str(frame))
    if image is None:
        raise OSError(f"Cannot decode {frame}")
    height, width = image.shape[:2]
    scale = min(1.0, settings["max_width"] / width)
    size = (round(width * scale), round(height * scale))
    if size != (width, height):
        image = cv2.resize(image, size)
    low, high = color_limits
    norm = np.clip((heat - low) / (high - low + 1e-9), 0, 1)
    norm[norm < settings["threshold"]] = 0
    norm = np.clip(cv2.resize(norm, size, interpolation=cv2.INTER_CUBIC), 0, 1)
    norm = cv2.GaussianBlur(norm, (0, 0), max(1.0, size[0] / 180))
    palette = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (np.clip(norm, 0, 1) ** settings["gamma"] * settings["alpha_max"])[..., None]
    image = (image * (1 - alpha) + palette * alpha).astype(np.uint8)

    color = (0, 0, 255) if label else (0, 200, 0)
    tag = "ANOMALY" if label else "normal"
    identifier = f"{scene} | {frame.parents[2].name}/{frame.parent.name} | f{frame_key(frame)}"
    cv2.rectangle(image, (0, 0), (size[0] - 1, size[1] - 1), color, 3 if label else 1)
    cv2.putText(image, identifier, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, f"GT:{tag}  score:{score:.3f}", (8, 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2, cv2.LINE_AA)
    cv2.putText(image, "red heat = high recon error (appearance anomaly)", (8, size[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, settings["jpeg_quality"]])
    if not success:
        raise OSError(f"Cannot encode {frame}")
    return encoded.tobytes(), float((norm >= 0.55).mean())


def output_path(frame):
    return Path(frame.parents[2].name) / frame.parent.name / frame.name


def render_frames(paths, labels, scores, heats, task, limits, settings, output, indices):
    def write_frame(index):
        frame = paths[index]
        relative = output_path(frame)
        image, warm_fraction = render(
            frame, heats[index], labels[index], scores[index], task["display_scene"], limits, settings
        )
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as f:
            f.write(image)
        return relative, len(image), hashlib.sha256(image).hexdigest(), warm_fraction

    videos = {}
    with ThreadPoolExecutor(max_workers=settings["render_workers"]) as pool:
        for start in range(0, len(indices), 128):
            for relative, size, digest, fraction in pool.map(write_frame, indices[start:start + 128]):
                key = relative.parent.as_posix()
                if key not in videos:
                    videos[key] = {"frames": 0, "size_bytes": 0, "digest": hashlib.sha256(), "max_warm_fraction": 0.0}
                entry = videos[key]
                entry["frames"] += 1
                entry["size_bytes"] += size
                entry["digest"].update(f"{relative.name}:{digest}\n".encode())
                entry["max_warm_fraction"] = max(entry["max_warm_fraction"], fraction)
            if (start // 128 + 1) % 20 == 0:
                print(f"rendering {min(start + 128, len(indices))}/{len(indices)}", flush=True)
    for entry in videos.values():
        entry["sha256"] = entry.pop("digest").hexdigest()
    return videos


def main(config_path):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input-repo", required=True, type=Path)
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--phase", required=True, choices=("preview", "full"))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    config = json.loads(config_path.read_text())
    task = config["scenes"][args.scene]
    settings = config["rendering"]
    scene_dir = Path(config["data_root"]) / task["dataset_scene"]
    device = torch.device("cuda:0")
    base = args.experiment_dir / "visualizations" / args.run_id / task["display_scene"]
    base.mkdir(parents=True, exist_ok=False)
    metric = json.loads((args.input_repo / task["result"]).read_text())
    checkpoint = args.input_repo / task["checkpoint"]
    digest = sha(checkpoint)
    if digest != task["checkpoint_sha256"] or digest != metric["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint digest does not match the recorded evaluation: {checkpoint}")
    if (metric["scene"], metric["seed"], metric["auc_percent"]) != (args.scene, config["seed"], task["auc_percent"]):
        raise ValueError(f"Scene, seed or AUC disagrees with the run plan: {task['result']}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    paths, labels, expected_scores, fingerprint = read_test_frames(
        scene_dir, args.input_repo / task["scores"], metric["frames"]
    )
    print(f"{config['method']}/{args.scene} seed={config['seed']} AUC={task['auc_percent']:.6f} frames={len(paths)} "
          f"phase={args.phase} gpu={torch.cuda.get_device_name(device)}", flush=True)
    heats, scores = infer(paths, state, config["variant"], config["seed"], settings, device)
    if not np.isfinite(heats).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite reconstruction errors")
    score_delta = float(np.max(np.abs(scores - expected_scores)))
    if score_delta > settings["score_tolerance"]:
        raise ValueError(f"Model scores differ from the saved evaluation by {score_delta:.6g}")
    print(f"maximum difference from recorded test scores: {score_delta:.6g}", flush=True)

    percentiles = [settings["pmin"], settings["pmax"]]
    smoothed = np.stack([smooth_patch_map(heat) for heat in heats])
    calibrations = {"legacy": heats, "smoothed": smoothed}
    if args.phase == "preview":
        lookup = {path.relative_to(scene_dir).as_posix(): i for i, path in enumerate(paths)}
        indices = [lookup[frame] for frame in task["preview_frames"]]
        modes = list(calibrations)
    else:
        indices = range(len(paths))
        modes = [settings["calibration"]]
    renderings = {}
    for mode in modes:
        limits = np.percentile(calibrations[mode], percentiles).tolist()
        destination = base / mode if args.phase == "preview" else base
        print(f"{mode} color limits: {limits}", flush=True)
        renderings[mode] = {
            "color_limits": limits,
            "videos": render_frames(paths, labels, scores, smoothed, task, limits, settings, destination, indices),
        }
    output = args.experiment_dir / "results" / f"{args.scene}_{args.run_id}.json"
    save_json(output, {
        "method": config["method"], "variant": config["variant"], "scene": args.scene,
        "seed": config["seed"], "run_id": args.run_id, "phase": args.phase, "source_commit": args.source_commit,
        "checkpoint": task["checkpoint"], "checkpoint_sha256": digest, "evaluation": task["result"],
        "evaluation_auc_percent": task["auc_percent"], "evaluation_max_score_delta": score_delta,
        "evaluation_split_fingerprint": metric.get("split_fingerprint"),
        "test_split_fingerprint": fingerprint, "data_root": config["data_root"], "split": "test",
        "test_frames": len(paths), "rendered_frames": len(indices), "output": str(base),
        "preview_frames": task["preview_frames"] if args.phase == "preview" else [],
        "renderings": renderings,
        "environment": {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(device), "opencv": cv2.__version__},
    })
    print(f"completed {output}", flush=True)
