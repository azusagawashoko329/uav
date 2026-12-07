"""Build DA paper figures from the archived publication test scores."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
from statistics import mean, stdev
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
PUBLICATION = ROOT / "ablation/da/publication"
FIGURES = ROOT / "Visualization/da"
SEEDS = (42, 43, 44)
METHODS = {
    "PT-RD": ("20261117_pt_rd", "pt_rd", "#3d5272"),
    "HAP-RD": ("20261117_hap_rd", "hap_rd", "#126f65"),
    "HAP-RD-Lite": ("20261126_hap_rd_lite", "hap_rd_lite_q4", "#ac4f28"),
}
SCENES = {
    "bike": "Bike Roundabout", "crossroads": "Crossroads", "farmland": "Farmland Inspection",
    "highway": "Highway", "railway": "Railway Inspection", "solar": "Solar Panel Inspection",
    "vehicle": "Vehicle Roundabout",
}
ANOMALY = "#a53149"
NORMAL = "#476a95"
SPAN = "#f7d9df"


@dataclass
class SceneData:
    keys: list
    labels: np.ndarray
    scores: dict


@dataclass(frozen=True)
class Case:
    scene: str
    video: str
    start: int
    end: int
    event: int
    normal: int
    anomaly: int
    median_auc: float
    auc_range: float


def load_json(path):
    return json.loads(path.read_text())


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def save_plot(fig, path, svg=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    if svg:
        fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": "#1d2838",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#6d7884",
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": "#465366", "ytick.color": "#465366", "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 120,
    })


def load_scores():
    scenes, models, sources = {}, {}, []
    data_roots = set()
    for method, (prefix, variant, _) in METHODS.items():
        for seed in SEEDS:
            experiment = PUBLICATION / f"{prefix}_s{seed}"
            record = load_json(experiment / "record.json")
            config = load_json(experiment / "config.json")
            if (record["status"], config["variant"], config["seed"]) != ("completed", variant, seed):
                raise ValueError(f"Unexpected publication model: {experiment}")
            data_roots.add(config["training"]["data_root"])
            if method in models and models[method] != config["model"]:
                raise ValueError(f"Architectures vary across seeds: {experiment}")
            models[method] = config["model"]
            if variant == "hap_rd_lite_q4" and models[method]["q_groups"] != 4:
                raise ValueError("Expected the four-independent-Q Lite model")
            for scene in SCENES:
                score_path = experiment / "results" / f"{scene}_scores.csv"
                metric_path = experiment / "results" / f"{scene}.json"
                metric = load_json(metric_path)
                with score_path.open(newline="") as file:
                    rows = list(csv.DictReader(file))
                keys = [(row["video"], row["frame"]) for row in rows]
                labels = np.array([int(row["label"]) for row in rows])
                scores = np.array([float(row["anomaly_score"]) for row in rows])
                if scene not in scenes:
                    scenes[scene] = SceneData(keys, labels, {name: [] for name in METHODS})
                data = scenes[scene]
                if keys != data.keys or len(keys) != len(set(keys)) or not np.array_equal(labels, data.labels):
                    raise ValueError(f"Test frame keys or labels disagree: {score_path}")
                if not np.isfinite(scores).all() or set(labels) != {0, 1}:
                    raise ValueError(f"Invalid saved scores or labels: {score_path}")
                auc = roc_auc_score(labels, scores) * 100
                if (len(rows), labels.sum(), seed) != (metric["frames"], metric["positive_frames"], metric["seed"]):
                    raise ValueError(f"Frame inventory disagrees with {metric_path}")
                if not np.isclose(auc, metric["auc_percent"], atol=1e-9, rtol=0):
                    raise ValueError(f"Recalculated AUC disagrees with {metric_path}")
                data.scores[method].append(scores)
                sources.append((method, seed, scene, score_path.relative_to(ROOT).as_posix(),
                                metric_path.relative_to(ROOT).as_posix(), record["source_commit"],
                                metric["split_fingerprint"], len(rows), int(labels.sum()), auc))
    for scene, data in scenes.items():
        if len({row[6] for row in sources if row[2] == scene}) != 1:
            raise ValueError(f"Test split fingerprints differ for {scene}")
        data.scores = {method: np.stack(scores) for method, scores in data.scores.items()}
    (data_root,) = data_roots
    return scenes, models, sources, Path(data_root)


def label_runs(labels):
    edges = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    return list(zip(edges[:-1], edges[1:]))


def case_candidates(scenes):
    candidates = []
    for scene, data in scenes.items():
        videos = np.array([video for video, _ in data.keys])
        for video in dict.fromkeys(videos):
            indices = np.flatnonzero(videos == video)
            labels = data.labels[indices]
            runs = label_runs(labels)
            for event, (left, right) in enumerate(runs):
                if labels[left] == 0 or right - left < 12:
                    continue
                before = min(72, left - runs[event - 1][0]) if event else 0
                after = min(72, runs[event + 1][1] - right) if event + 1 < len(runs) else 0
                windows = [(left - before, right + after)]
                if right - left > 240:
                    windows = [(left - before, left + 156), (right - 156, right + after)]
                for start, end in windows:
                    trial = indices[start:end]
                    truth = labels[start:end]
                    abnormal = int(truth.sum())
                    normal = len(truth) - abnormal
                    if normal < 24:
                        continue
                    aucs = np.array([[roc_auc_score(truth, scores[trial]) for scores in values]
                                     for values in data.scores.values()])
                    candidates.append(Case(scene, str(video), int(trial[0]), int(trial[-1]) + 1,
                                           int(indices[left]), normal, abnormal,
                                           float(np.median(aucs)), float(np.ptp(aucs.mean(axis=1)))))
    return candidates


def select_cases(candidates):
    ranking = sorted(candidates, key=lambda case: (-case.median_auc, -min(case.normal, case.anomaly),
                                                   case.scene, case.video, case.start))
    selected = [("scene_example", next(case for case in ranking if case.scene == scene)) for scene in SCENES]
    seen = {(case.scene, case.video) for _, case in selected}
    extra_scenes = set()
    for case in ranking:
        key = (case.scene, case.video)
        if case.median_auc >= .84 and key not in seen and case.scene not in extra_scenes:
            selected.append(("additional_clear_example", case))
            seen.add(key)
            extra_scenes.add(case.scene)
            if len(extra_scenes) == 3:
                break

    def available(candidate):
        return not any(a.scene == candidate.scene and a.video == candidate.video and
                       a.start < candidate.end and candidate.start < a.end for _, a in selected)

    for category, key in (("difficult_example", lambda case: case.median_auc),
                          ("method_disagreement", lambda case: -case.auc_range)):
        selected.append((category, min(filter(available, candidates), key=key)))
    return selected


def case_display(data, case):
    selection = slice(case.start, case.end)
    labels = data.labels[selection]
    frames = np.array([int(Path(frame).stem) for _, frame in data.keys[selection]])
    if np.any(np.diff(frames) <= 0):
        raise ValueError(f"Non-increasing numeric frame IDs in {case.video}")
    edges = np.r_[frames[0] - .5, (frames[:-1] + frames[1:]) / 2, frames[-1] + .5]
    spans = [(edges[start], edges[end]) for start, end in label_runs(labels) if labels[start]]
    return selection, labels, frames, spans


def shade_events(axis, spans):
    for start, end in spans:
        axis.axvspan(start, end, color=SPAN, lw=0, zorder=0)


def score_axis(axis, method, frames, spans, scores):
    color = METHODS[method][2]
    center, spread = scores.mean(0), scores.std(0, ddof=1)
    shade_events(axis, spans)
    axis.fill_between(frames, center - spread, center + spread, color=color, alpha=.15, linewidth=0)
    axis.plot(frames, center, lw=1.1, color=color)
    axis.yaxis.grid(True, color="#dce3ec", lw=.55)
    axis.margins(x=0)
    axis.set_ylabel("Score")
    axis.set_title(method, fontsize=9, color=color, loc="left", pad=4)


def rgb_examples(data_root, case, data, labels):
    video_dir = data_root / SCENES[case.scene] / case.video
    saved_labels = data.labels[[video == case.video for video, _ in data.keys]]
    source_labels = np.load(video_dir.with_suffix(".npy"), allow_pickle=False).ravel()
    if not np.array_equal(source_labels, saved_labels):
        raise ValueError(f"Dataset labels disagree with the archived scores: {video_dir}")
    positive = np.flatnonzero(labels)
    middle = (positive[0] + positive[-1]) // 2
    before = (positive[0] - 1) // 2 if positive[0] else None
    after = (positive[-1] + len(labels)) // 2 if positive[-1] + 1 < len(labels) else None
    indices = sorted(set(i for i in (0 if before is None else before, middle,
                                      len(labels) - 1 if after is None else after) if i is not None))
    examples = []
    for index in indices:
        video, frame = data.keys[case.start + index]
        path = data_root / SCENES[case.scene] / video / frame
        with Image.open(path) as src:
            rgb = src.convert("RGB")
            rgb.thumbnail((540, 340), Image.Resampling.LANCZOS)
        examples.append((rgb, frame, int(labels[index]), path.relative_to(data_root).as_posix()))
    return examples


def make_timelines(output, scenes, data_root):
    comparison = output / "comparison/frame_scores"
    chosen = select_cases(case_candidates(scenes))
    case_rows, frame_rows = [], []
    compact_rows = []
    for index, (category, case) in enumerate(chosen, 1):
        data = scenes[case.scene]
        selection, labels, frames, spans = case_display(data, case)
        stem = f"case_{index:02d}_{case.scene}_{case.video.replace('/test/', '_')}"
        examples = rgb_examples(data_root, case, data, labels)
        case_rows.append((stem, category, case.scene, case.video, frames[0], frames[-1],
                          int(Path(data.keys[case.event][1]).stem), case.normal, case.anomaly,
                          case.median_auc, case.auc_range))
        frame_rows.extend((stem, frame, label, str(path)) for _, frame, label, path in examples)
        fig = plt.figure(figsize=(7.6, 6.7), layout="constrained")
        outer = fig.add_gridspec(4, 1, height_ratios=(1.35, 1, 1, 1))
        thumbnails = outer[0].subgridspec(1, len(examples))
        for slot, (rgb, frame, label, _) in enumerate(examples):
            axis = fig.add_subplot(thumbnails[slot])
            axis.imshow(rgb, interpolation="none")
            axis.set_title(f"Frame {Path(frame).stem}  |  {'Anomaly' if label else 'Normal'}",
                           fontsize=8, color=ANOMALY if label else NORMAL, loc="center")
            axis.set_axis_off()
        title = f"{SCENES[case.scene]}  /  {case.video.replace('/test/', ' · ')}"
        fig.suptitle(title, fontsize=13, weight="bold")
        series = []
        for position, method in enumerate(METHODS):
            axis = fig.add_subplot(outer[position + 1])
            scores = data.scores[method][:, selection]
            score_axis(axis, method, frames, spans, scores)
            if position == len(METHODS) - 1:
                axis.set_xlabel("Original frame index")
            else:
                axis.tick_params(labelbottom=False)
            series.append(scores)
            avg, sd = scores.mean(0), scores.std(0, ddof=1)
            rows = zip(frames, labels, *scores, avg, sd)
            prefix = output / method / "frame_scores" / stem
            write_csv(prefix.with_suffix(".csv"),
                      ("frame_index", "label", *[f"score_s{seed}" for seed in SEEDS], "mean_score", "sample_sd"),
                      rows)
            single, pane = plt.subplots(figsize=(5.9, 2.25), layout="constrained")
            score_axis(pane, method, frames, spans, scores)
            pane.set_title(title, loc="right", fontsize=8, pad=4)
            pane.set_xlabel("Original frame index")
            if spans:
                pane.legend(handles=[Patch(facecolor=SPAN, label="GT anomaly")], loc="upper left", fontsize=7)
            save_plot(single, prefix)
        fig.legend(handles=[Patch(facecolor=SPAN, label="GT anomaly"),
                            Line2D([0], [0], color="#526372", label="3-seed mean ± sample SD")],
                   loc="outside lower center", ncols=2, fontsize=8)
        save_plot(fig, comparison / stem, svg=True)
        fields = [f"{method}_{key}" for method in METHODS for key in
                  (*[f"s{seed}" for seed in SEEDS], "mean", "sample_sd")]
        columns = [col for scores in series for col in (*scores, scores.mean(0), scores.std(0, ddof=1))]
        write_csv(comparison / f"{stem}.csv", ("frame_index", "label", *fields), zip(frames, labels, *columns))
        paper_example = category == "scene_example" and case.scene in {"farmland", "highway"}
        if paper_example or category == "difficult_example":
            compact_rows.append((title, frames, spans, series))
    write_csv(comparison / "cases.csv",
              ("case", "selection", "scene", "video", "start_frame", "end_frame", "full_event_start_frame",
               "normal_frames", "anomaly_frames", "median_window_auc_9_runs", "method_mean_auc_range"),
              case_rows)
    write_csv(comparison / "illustrated_frames.csv", ("case", "frame", "label", "original_rgb_path"), frame_rows)
    fig, axes = plt.subplots(len(compact_rows), len(METHODS), figsize=(8.7, 5.5), layout="constrained")
    for row, (title, frames, spans, series) in enumerate(compact_rows):
        for col, (method, scores) in enumerate(zip(METHODS, series)):
            axis = axes[row, col]
            score_axis(axis, method, frames, spans, scores)
            if col == 0:
                axis.set_ylabel(f"{title.split('  /')[0]}\nScore")
            else:
                axis.set_ylabel("")
            if row == len(compact_rows) - 1:
                axis.set_xlabel("Original frame index")
    fig.legend(handles=[Patch(facecolor=SPAN, label="GT anomaly"),
                        Line2D([0], [0], color="#526372", label="3-seed mean ± sample SD")],
               loc="outside lower center", ncols=2, fontsize=8)
    save_plot(fig, comparison / "paper_panels", svg=True)
    return case_rows


def distribution(values, labels):
    edges = np.linspace(values.min(), np.nextafter(values.max(), np.inf), 41)
    groups = {}
    for label in (0, 1):
        counts = np.stack([np.histogram(scores[labels == label], bins=edges)[0] for scores in values])
        if np.any(counts.sum(1) != int((labels == label).sum())):
            raise ValueError("Histogram omitted frames")
        groups[label] = counts
    return edges, groups


def draw_distribution(axis, edges, groups):
    for label, color in ((0, NORMAL), (1, ANOMALY)):
        counts = groups[label]
        density = counts / (counts.sum(1, keepdims=True) * np.diff(edges))
        axis.stairs(density.mean(0), edges, color=color, fill=True, alpha=.18, lw=0)
        axis.stairs(density.mean(0), edges, color=color, lw=1)
    axis.set_xlabel("Anomaly score")
    axis.set_ylabel("Density")
    axis.yaxis.grid(True, color="#dce3ec", lw=.55)


def make_distributions(output, scenes):
    choices = ("bike", "highway", "solar", "vehicle")
    compare, panels = plt.subplots(len(METHODS), len(choices), figsize=(10, 6.0), layout="constrained")
    handles = [Line2D([0], [0], color=NORMAL, label="Normal"), Line2D([0], [0], color=ANOMALY, label="Anomaly")]
    combined_rows = []
    header = ("scene", "seed", "label", "bin_left", "bin_right", "count", "class_frames", "density")
    for mi, method in enumerate(METHODS):
        fig, axes = plt.subplots(2, 4, figsize=(10, 4.8), layout="constrained")
        rows = []
        for si, (scene, data) in enumerate(scenes.items()):
            edges, groups = distribution(data.scores[method], data.labels)
            for label, counts in groups.items():
                for seed, group in zip(SEEDS, counts):
                    total = int(group.sum())
                    rows.extend((scene, seed, label, left, right, count, total, count / (total * (right - left)))
                                for left, right, count in zip(edges[:-1], edges[1:], group))
            axis = axes.flat[si]
            draw_distribution(axis, edges, groups)
            axis.set_title(SCENES[scene], fontsize=9)
            if scene in choices:
                panel = panels[mi, choices.index(scene)]
                draw_distribution(panel, edges, groups)
                panel.set_title(SCENES[scene] if mi == 0 else "", fontsize=8)
                if mi != len(METHODS) - 1:
                    panel.set_xlabel("")
                if scene == choices[0]:
                    panel.set_ylabel(f"{method}\nDensity")
                else:
                    panel.set_ylabel("")
        axes.flat[-1].axis("off")
        fig.legend(handles=handles, loc="outside lower center", ncols=2)
        fig.suptitle(method, weight="bold")
        prefix = output / method / "score_distribution/test_scores"
        save_plot(fig, prefix, svg=True)
        write_csv(prefix.with_suffix(".csv"), header, rows)
        combined_rows.extend((method, *row) for row in rows if row[0] in choices)
    compare.legend(handles=handles, loc="outside lower center", ncols=2)
    prefix = output / "comparison/score_distribution/paper_panels"
    save_plot(compare, prefix, svg=True)
    write_csv(prefix.with_suffix(".csv"), ("method", *header), combined_rows)


def average_roc(curves):
    """Average traces while preserving both ends of each vertical segment."""
    grid = np.unique(np.concatenate([fpr for fpr, _ in curves]))
    traces = []
    for fpr, tpr in curves:
        support, first, count = np.unique(fpr, return_index=True, return_counts=True)
        after = tpr[first + count - 1]
        before = tpr[first]
        match = np.searchsorted(support, grid).clip(1, len(support) - 1)
        lo = match - 1
        frac = (grid - support[lo]) / (support[match] - support[lo])
        between = after[lo] + frac * (before[match] - after[lo])
        exact = np.searchsorted(support, grid).clip(0, len(support) - 1)
        exact_mask = support[exact] == grid
        ends = np.column_stack((np.where(exact_mask, before[exact], between),
                                np.where(exact_mask, after[exact], between)))
        traces.append(ends.ravel())
    return np.repeat(grid, 2), np.mean(traces, axis=0)


def draw_roc_baseline(axis):
    axis.plot([0, 1], [0, 1], lw=.8, ls="--", color="#8f99a7")
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate")
    axis.grid(True, color="#dce3ec", lw=.55)


def make_roc_and_params(output, scenes, models):
    comparison = output / "comparison"
    roc_fig, roc_axis = plt.subplots(figsize=(5.45, 4.45), layout="constrained")
    params_fig, params_axis = plt.subplots(figsize=(5.8, 3.7), layout="constrained")
    per_seed_rows, macro_rows = [], []
    for method, (_, _, color) in METHODS.items():
        roc_dir = output / method / "roc"
        scene_fig, panels = plt.subplots(2, 4, figsize=(9.6, 4.9), layout="constrained")
        curves, points, by_seed = [], [], {seed: [] for seed in SEEDS}
        for si, (scene, data) in enumerate(scenes.items()):
            local = []
            for seed, score in zip(SEEDS, data.scores[method]):
                fpr, tpr, thresholds = roc_curve(data.labels, score)
                auc = roc_auc_score(data.labels, score) * 100
                eer = float(fpr[np.argmin(abs(1 - tpr - fpr))])
                by_seed[seed].append((auc, eer))
                local.append((fpr, tpr))
                points.extend((scene, seed, x, y, threshold) for x, y, threshold in zip(fpr, tpr, thresholds))
            curves.extend(local)
            axis = panels.flat[si]
            draw_roc_baseline(axis)
            fpr, tpr = average_roc(local)
            axis.plot(fpr, tpr, color=color, lw=1.3)
            axis.set_title(SCENES[scene], fontsize=8.5)
        panels.flat[-1].axis("off")
        scene_fig.suptitle(f"{method}  /  per-scene ROC", weight="bold")
        save_plot(scene_fig, roc_dir / "scenes", svg=True)
        write_csv(roc_dir / "scenes.csv", ("scene", "seed", "fpr", "tpr", "threshold"), points)
        macro_auc = [mean(value[0] for value in by_seed[seed]) for seed in SEEDS]
        macro_eer = [mean(value[1] for value in by_seed[seed]) for seed in SEEDS]
        fpr, tpr = average_roc(curves)
        auc = mean(macro_auc)
        area = np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)
        if not np.isclose(area * 100, auc, atol=1e-9, rtol=0):
            raise ValueError(f"Macro ROC does not reproduce mean AUC for {method}")
        label = f"{method}  {auc:.2f}%"
        roc_axis.plot(fpr, tpr, color=color, lw=1.6, label=label)
        fig, axis = plt.subplots(figsize=(4.9, 4.1), layout="constrained")
        draw_roc_baseline(axis)
        axis.plot(fpr, tpr, color=color, lw=1.6, label=label)
        axis.legend(loc="lower right")
        save_plot(fig, roc_dir / "macro", svg=True)
        write_csv(roc_dir / "macro.csv", ("fpr", "tpr"), zip(fpr, tpr))
        macro_rows.extend((method, x, y) for x, y in zip(fpr, tpr))
        count = models[method]["params"]
        point_rows = [(method, seed, count, a, e) for seed, a, e in zip(SEEDS, macro_auc, macro_eer)]
        per_seed_rows.extend(point_rows)
        fields = ("method", "seed", "trainable_parameters", "macro_auc_percent", "macro_eer")
        write_csv(output / method / "auc_params/points.csv", fields, point_rows)
        params_axis.scatter([count] * len(SEEDS), macro_auc, marker="o", s=16, color=color, alpha=.45, zorder=2)
        params_axis.errorbar(count, auc, yerr=stdev(macro_auc), fmt="D", color=color, ms=5, capsize=4, zorder=3)
        offset = (-7, 9) if method == "PT-RD" else (7, 9)
        params_axis.annotate(f"{method}\n{count / 1e6:.2f} M · {auc:.2f}%",
                             (count, auc), xytext=offset, textcoords="offset points",
                             ha="right" if method == "PT-RD" else "left", fontsize=8, color=color)
    draw_roc_baseline(roc_axis)
    roc_axis.legend(loc="lower right", fontsize=8)
    save_plot(roc_fig, comparison / "roc/macro", svg=True)
    write_csv(comparison / "roc/macro.csv", ("method", "fpr", "tpr"), macro_rows)
    params_axis.set(xscale="log", xlim=(2.5e6, 1.42e8), ylim=(83.25, 86.45),
                    xlabel="Trainable parameters (millions, log scale)", ylabel="DA macro AUC (%)")
    ticks = np.array([3, 5, 10, 20, 40, 80, 120])
    params_axis.set_xticks(ticks * 1e6, labels=[str(tick) for tick in ticks])
    params_axis.minorticks_off()
    params_axis.yaxis.grid(True, color="#dce3ec", lw=.6)
    params_axis.legend(handles=[Line2D([0], [0], marker="o", color="#667584", ls="", label="Individual seed"),
                               Line2D([0], [0], marker="D", color="#667584", ls="", label="Mean ± sample SD")],
                       loc="lower right", fontsize=8)
    save_plot(params_fig, comparison / "auc_params/auc_params", svg=True)
    write_csv(comparison / "auc_params/points.csv", fields, per_seed_rows)


def write_manifest(output, manifest, source_commit, cases, sources):
    folders = [output / "comparison"]
    folders.extend(output / method / fig_type for method in METHODS
                   for fig_type in ("frame_scores", "score_distribution", "roc", "auc_params"))
    files = sorted(path for folder in folders for path in folder.rglob("*")
                   if path.suffix in {".csv", ".pdf", ".svg"})
    metadata = {
        "dataset": "Drone-Anomaly", "split": "test", "seeds": SEEDS,
        "render_source_commit": source_commit, "verified_score_tables": len(sources),
        "cases": len(cases), "producer_script": "scripts/plot_da_publication.py",
        "score_sources": "comparison/sources.csv", "path_base": "Visualization/da",
        "artifacts": [{"path": path.relative_to(output).as_posix(), "status": "present",
                       "size_bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "storage": "git"} for path in files],
    }
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURES)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    plot_style()
    scenes, models, sources, data_root = load_scores()
    write_csv(args.output / "comparison/sources.csv",
              ("method", "seed", "scene", "scores", "metric", "source_commit", "split_fingerprint",
               "test_frames", "positive_frames", "auc_percent"), sources)
    cases = make_timelines(args.output, scenes, data_root)
    make_distributions(args.output, scenes)
    make_roc_and_params(args.output, scenes, models)
    write_manifest(args.output, args.manifest, args.source_commit, cases, sources)
    print(f"Verified {len(sources)} scene/seed score files. Rendered {len(cases)} cases.")


if __name__ == "__main__":
    main()
