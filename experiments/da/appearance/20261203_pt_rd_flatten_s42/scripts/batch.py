"""Preflight and supervise the paired three-seed PT-RD flatten ablation."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
SOURCE = EXPERIMENT.parents[3]
sys.path.insert(0, str(SOURCE))

import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.nn import functional as F

from model.publication_rd import architecture_guard, build_publication_model, publication_match
from scripts.da_publication_scene import SCENES, config, data_manifest, now, save_json, sha


def load(path):
    return json.loads(path.read_text())


def git(directory, *args, timeout=60):
    return subprocess.check_output(["git", *args], cwd=directory, text=True, timeout=timeout).strip()


def preflight(workspace, plan):
    source_commit = git(SOURCE, "rev-parse", "HEAD")
    if git(SOURCE, "status", "--porcelain"):
        raise RuntimeError("Preflight requires a clean source checkout")

    fingerprints = {}
    data_root = None
    for relative in plan["experiments"]:
        exp = SOURCE / relative
        actual = workspace / relative
        cfg = config(exp)
        baseline = config(SOURCE / plan["baseline_experiments"][str(cfg["seed"])])
        if sha(exp / "config.json") != sha(actual / "config.json"):
            raise ValueError(f"Workspace configuration differs in {relative}")
        if cfg["model"] != baseline["model"] or cfg["training"] != baseline["training"]:
            raise ValueError(f"PT-RD architecture or training parameters differ in {relative}")
        if cfg["variant"] != "pt_rd_flatten" or cfg["evaluation"]["topk"] is not None:
            raise ValueError(f"Wrong experiment variant in {relative}")
        data_root = Path(cfg["training"]["data_root"])

    for scene, name in SCENES.items():
        train, _, fingerprint = data_manifest(data_root / name)
        if len(train) != plan["scene_train_frames"][scene]:
            raise ValueError(f"Unexpected training frame inventory for {scene}")
        for baseline in plan["baseline_experiments"].values():
            metric = load(workspace / baseline / "results" / f"{scene}.json")
            if metric["split_fingerprint"] != fingerprint:
                raise ValueError(f"Train/test split differs from the baseline in {baseline}/{scene}")
        fingerprints[scene] = fingerprint

    torch.set_num_threads(2)
    torch.manual_seed(42)
    control = build_publication_model("pt_rd", 42)
    torch.manual_seed(42)
    bn, dec = build_publication_model("pt_rd_flatten", 42)
    for original, current in zip(control, (bn, dec), strict=True):
        for name, tensor in original.state_dict().items():
            torch.testing.assert_close(current.state_dict()[name], tensor, rtol=0, atol=0)
    del control
    guard = architecture_guard(bn, dec, "pt_rd_flatten")
    if guard["trainable_parameters"] != 89_079_104 or guard["match"]["error"] != "flatten_cosine":
        raise ValueError("Unexpected architecture or scoring metadata")
    taps = [torch.randn(2, 256, 768) for _ in range(4)]
    reconstructions = dec(bn(taps))
    flattened = torch.stack([
        1 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)
        for a, b in zip(taps, reconstructions, strict=True)
    ]).mean(0)
    baseline_topk = torch.stack([
        (1 - F.cosine_similarity(a, b, dim=-1)).topk(5, dim=-1).values.mean(-1)
        for a, b in zip(taps, reconstructions, strict=True)
    ]).mean(0)
    flat_score = publication_match(taps, reconstructions, "pt_rd_flatten")
    torch.testing.assert_close(flat_score, flattened)
    torch.testing.assert_close(publication_match(taps, reconstructions, "pt_rd"), baseline_topk)
    if torch.allclose(flat_score, baseline_topk):
        raise RuntimeError("Flatten cosine and Top-5 returned the same synthetic scores")
    flat_score.mean().backward()
    for module in (bn, dec):
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in module.parameters()):
            raise RuntimeError("Nonfinite or missing gradients in PT-RD flatten")

    files = git(SOURCE, "ls-files", "model/*.py").splitlines()
    files.extend(("scripts/da_publication_scene.py", "scripts/da_publication_scheduler.py"))
    for exp in plan["experiments"]:
        files.extend(git(SOURCE, "ls-files", f"{exp}/config.json", f"{exp}/scripts", f"{exp}/run_plan.json").splitlines())
    audit = {
        "status": "passed", "source_commit": source_commit, "torch": torch.__version__,
        "guard": guard, "split_fingerprints": fingerprints,
        "initial_weights_equal_to_pt_rd": True, "flatten_formula_verified": True,
        "top5_formula_verified": True, "forward_backward": "passed",
        "code_hashes": {path: sha(SOURCE / path) for path in files},
    }
    save_json(workspace / plan["preflight"], audit)
    return source_commit


def read_scores(path):
    with path.open(newline="") as file:
        return {(r["video"], r["frame"]): (int(r["label"]), float(r["anomaly_score"]))
                for r in csv.DictReader(file)}


def verified_comparison(workspace, manifest):
    scene_rows = []
    seed_rows = []
    for relative in manifest["experiments"]:
        exp = workspace / relative
        seed = config(exp)["seed"]
        baseline = workspace / manifest["baseline_experiments"][str(seed)] / "results"
        paired = []
        for scene in SCENES:
            result = load(exp / "results" / f"{scene}.json")
            control = load(baseline / f"{scene}.json")
            if (result["variant"], result["seed"], result["epochs"], result["source_commit"], result["run_id"]) != (
                    "pt_rd_flatten", seed, 30, manifest["source_commit"], manifest["run_id"]):
                raise ValueError(f"Run identity mismatch for {exp.name}/{scene}")
            if result["guard"]["match"]["error"] != "flatten_cosine" or result["split_fingerprint"] != control["split_fingerprint"]:
                raise ValueError(f"Scoring or split mismatch for {exp.name}/{scene}")
            checkpoint = exp / result["checkpoint"]
            if sha(checkpoint) != result["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch for {checkpoint}")
            scores = read_scores(exp / "results" / f"{scene}_scores.csv")
            original = read_scores(baseline / f"{scene}_scores.csv")
            if scores.keys() != original.keys() or len(scores) != result["frames"]:
                raise ValueError(f"Frame mismatch for {exp.name}/{scene}")
            labels, values = [], []
            for key, (label, score) in scores.items():
                if label != original[key][0] or not math.isfinite(score):
                    raise ValueError(f"Invalid label or score for {exp.name}/{scene}: {key}")
                labels.append(label)
                values.append(score)
            auc = 100 * roc_auc_score(labels, values)
            fpr, tpr, _ = roc_curve(labels, values)
            eer = float(fpr[abs(1 - tpr - fpr).argmin()])
            if not math.isclose(auc, result["auc_percent"], abs_tol=1e-9) or not math.isclose(eer, result["eer"], abs_tol=1e-9):
                raise ValueError(f"AUC or EER mismatch for {exp.name}/{scene}")
            row = {"seed": seed, "scene": scene, "frames": len(scores),
                   "top5_auc_percent": control["auc_percent"], "flatten_auc_percent": auc,
                   "top5_eer": control["eer"], "flatten_eer": eer}
            row["top5_minus_flatten_auc_pp"] = row["top5_auc_percent"] - auc
            row["top5_minus_flatten_eer"] = row["top5_eer"] - eer
            paired.append(row)
        scene_rows.extend(paired)
        seed_rows.append({"seed": seed, "scene": "macro", "frames": sum(r["frames"] for r in paired),
                          **{key: statistics.mean(r[key] for r in paired) for key in paired[0] if key not in {"seed", "scene", "frames"}}})
    out = workspace / manifest["base"] / "results"
    out.mkdir(parents=True, exist_ok=True)
    columns = list(seed_rows[0])
    with (out / "paired_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(scene_rows + seed_rows)
    statistics_by_metric = {key: {"mean": statistics.mean(r[key] for r in seed_rows),
                                  "sample_sd": statistics.stdev(r[key] for r in seed_rows)}
                            for key in columns if key not in {"seed", "scene", "frames"}}
    save_json(out / "review.json", {"status": "completed", "run_id": manifest["run_id"],
                                   "source_commit": manifest["source_commit"],
                                   "verified_scenes": len(scene_rows), "paired_macro": seed_rows,
                                   "statistics": statistics_by_metric})
    lines = ["# PT-RD Top-5 与整图余弦的三种子配对", "",
             "| seed | Top-5 AUC (%) | Flatten AUC (%) | Top-5 − Flatten (pp) | Top-5 EER | Flatten EER |",
             "|---|---:|---:|---:|---:|---:|"]
    fields = ("top5_auc_percent", "flatten_auc_percent", "top5_minus_flatten_auc_pp", "top5_eer", "flatten_eer")
    for row in seed_rows:
        lines.append(f"| {row['seed']} | " + " | ".join(f"{row[key]:.6f}" for key in fields) + " |")
    lines.append("| 均值 ± 样本 SD | " + " | ".join(
        f"{statistics_by_metric[key]['mean']:.6f} ± {statistics_by_metric[key]['sample_sd']:.6f}" for key in fields) + " |")
    lines.extend(["", "每个种子的结果按 DA 七场景等权宏平均。表中差值按 Top-5 减 Flatten 计算。"
                  "本对照同时替换训练目标和测试评分，适用于其联合贡献。", "",
                  "[逐场景配对数据](paired_metrics.csv) · [核验结果](review.json)", ""])
    (out / "summary.md").write_text("\n".join(lines))
    for relative in manifest["experiments"]:
        exp = workspace / relative
        record = load(exp / "record.json")
        record["review_status"] = "passed_postrun_audit"
        record["review_report"] = (out / "review.json").relative_to(workspace).as_posix()
        save_json(exp / "record.json", record)
    return out


def register_results(workspace, manifest, out):
    experiment = workspace / manifest["experiments"][0]
    index_path = experiment / "artifacts.json"
    index = load(index_path)
    base = workspace / manifest["base"]
    paths = [*out.iterdir(), base / f"{manifest['run_id']}.scheduler.jsonl"]
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(workspace).as_posix()
        index["artifacts"] = [entry for entry in index["artifacts"] if entry["path"] != relative]
        index["artifacts"].append({
            "path": relative, "path_base": "workspace", "status": "present",
            "run_id": manifest["run_id"], "size_bytes": path.stat().st_size, "sha256": sha(path),
            "storage": "git",
            "producer_script": ("scripts/da_publication_scheduler.py" if path.suffix == ".jsonl"
                                else f"{manifest['experiments'][0]}/scripts/batch.py"),
            "inputs": [*manifest["experiments"], *manifest["baseline_experiments"].values()],
        })
    save_json(index_path, index)


def run(workspace, manifest_path):
    manifest = load(manifest_path)
    command = [sys.executable, str(SOURCE / "scripts/da_publication_scheduler.py"),
               "--manifest", str(manifest_path), "--workspace", str(workspace)]
    outcome = subprocess.run(command, cwd=SOURCE).returncode
    base = workspace / manifest["base"]
    events = base / f"{manifest['run_id']}.scheduler.jsonl"
    if outcome and events.exists():
        end = json.loads(events.read_text().splitlines()[-1])
        if end["kind"] == "all_finished" and end["failures"] and len(end["failures"]) < 21:
            print("Retrying unfinished scenes from their saved checkpoints", flush=True)
            outcome = subprocess.run([*command, "--resume"], cwd=SOURCE).returncode
    out = base / "results"
    if outcome:
        save_json(out / "review.json", {"status": "failed", "stage": "scheduler", "returncode": outcome})
        register_results(workspace, manifest, out)
        return outcome
    try:
        out = verified_comparison(workspace, manifest)
    except Exception as error:
        save_json(out / "review.json", {"status": "failed", "stage": "postrun audit", "error": str(error)})
        register_results(workspace, manifest, out)
        raise
    register_results(workspace, manifest, out)
    print(f"Paired comparison verified: {out / 'summary.md'}", flush=True)
    return 0


def archive(workspace, manifest, expected_head, branch):
    if (git(workspace, "rev-parse", "HEAD") != expected_head or
            git(workspace, "branch", "--show-current") != branch or
            git(workspace, "diff", "--cached", "--name-only")):
        print("Git branch, HEAD or staging changed. Run files are available locally for archival.", flush=True)
        return
    states = {Path(p).name: load(workspace / p / "record.json")["status"] for p in manifest["experiments"]}
    catalog = workspace / "experiments/CATALOG.csv"
    with catalog.open(newline="") as file:
        reader = csv.DictReader(file)
        fieldnames, rows = reader.fieldnames, list(reader)
    for row in rows:
        if row["id"] in states:
            row["status"] = states[row["id"]]
            if row["status"] == "completed":
                row["result_evidence"] = "results/summary.md"
    with catalog.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    index = workspace / "experiments/INDEX.md"
    lines = index.read_text().splitlines()
    for i, line in enumerate(lines):
        for exp in states:
            if not line.startswith(f"| [{exp}]("):
                continue
            columns = line.split("|")
            columns[2] = f" `{states[exp]}` "
            if states[exp] == "completed":
                columns[3] = f" [results/summary.md](da/appearance/{exp}/results/summary.md) "
            lines[i] = "|".join(columns)
    index.write_text("\n".join(lines) + "\n")

    paths = ["experiments/CATALOG.csv", "experiments/INDEX.md", f"{manifest['base']}/results"]
    scheduler_log = f"{manifest['base']}/{manifest['run_id']}.scheduler.jsonl"
    if (workspace / scheduler_log).exists():
        paths.append(scheduler_log)
    for exp in manifest["experiments"]:
        paths.extend(f"{exp}/{path}" for path in ("record.json", "artifacts.json", "logs", "results")
                     if (workspace / exp / path).exists())
    git(workspace, "add", "--", *paths)
    git(workspace, "diff", "--cached", "--check")
    subprocess.run([sys.executable, "scripts/check_experiments.py"], cwd=workspace, check=True)
    git(workspace, "commit", "--only", "-m", "experiment(da): archive PT-RD flatten ablation",
        "-m", f"Experiment: PT-RD flatten DA seeds 42/43/44\nDataset: da\nSource-Commit: {manifest['source_commit']}\n"
                f"Evidence: {manifest['base']}/results\nStatus: {'completed' if set(states.values()) == {'completed'} else 'failed'}",
        "--", *paths)
    local = git(workspace, "rev-parse", "HEAD")
    git(workspace, "-c", "http.version=HTTP/1.1", "push", "origin", branch, timeout=90)
    remote = git(workspace, "-c", "http.version=HTTP/1.1", "ls-remote", "--heads", "origin", branch).split()[0]
    if local != remote:
        raise RuntimeError(f"Remote commit {remote} differs from local {local}")
    print(f"Archive pushed and verified at {local}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive-head", help="Archive and push after the run if this workspace HEAD still matches")
    parser.add_argument("--archive-branch")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if args.phase == "prepare":
        plan = load(EXPERIMENT / "run_plan.json")
        source_commit = preflight(workspace, plan)
        run_id = now() + "_da_pt_rd_flatten_s42_s43_s44"
        save_json(args.manifest, {**plan, "source_commit": source_commit, "run_id": run_id})
        print(f"Preflight passed for {run_id} at {source_commit}", flush=True)
        return 0
    outcome = 1
    try:
        outcome = run(workspace, args.manifest.resolve())
    finally:
        if args.archive_head and args.archive_branch:
            archive(workspace, load(args.manifest), args.archive_head, args.archive_branch)
    return outcome


if __name__ == "__main__":
    raise SystemExit(main())
