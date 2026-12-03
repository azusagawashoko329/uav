"""Verify rendered DA test JPGs and expose them under Visualization/da."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "Visualization" / "da"


def export_report(path):
    report = json.loads(path.read_text())
    if report["phase"] != "full" or report["split"] != "test":
        raise ValueError(f"Expected a full test output manifest at {path}")
    experiment = path.parent.parent
    config = json.loads((experiment / "config.json").read_text())
    task = config["scenes"][report["scene"]]
    rendering = report["renderings"][config["rendering"]["calibration"]]
    source = Path(report["output"])
    destination = OUTPUT / config["method"] / "heatmap" / task["display_scene"]
    dataset = Path(config["data_root"]) / task["dataset_scene"]
    videos = {
        f"{p.parents[1].name}/{p.name}": p for p in dataset.glob("sequence*/test/*") if p.is_dir()
    }
    if videos.keys() != rendering["videos"].keys() or report["rendered_frames"] != report["test_frames"]:
        raise ValueError(f"Missing test videos or frames at {source}")

    pairs = []
    for relative, video in sorted(videos.items()):
        expected = {p.name for p in video.glob("*.jpg")}
        output_video = source / relative
        files = sorted(output_video.glob("*.jpg"), key=lambda p: int(p.stem))
        manifest = rendering["videos"][relative]
        if {p.name for p in files} != expected or len(files) != manifest["frames"]:
            raise ValueError(f"Test frame paths disagree with {output_video}")

        digest = hashlib.sha256()
        size = 0
        for image in files:
            contents = image.read_bytes()
            if not (contents.startswith(b"\xff\xd8") and contents.endswith(b"\xff\xd9")):
                raise ValueError(f"Invalid JPG file {image}")
            digest.update(f"{image.name}:{hashlib.sha256(contents).hexdigest()}\n".encode())
            size += len(contents)
            target = destination / relative / image.name
            if target.exists() and not image.samefile(target):
                raise FileExistsError(f"Unrelated JPG already exists at {target}")
            pairs.append((image, target))
        if (size, digest.hexdigest()) != (manifest["size_bytes"], manifest["sha256"]):
            raise ValueError(f"Rendered JPG bytes disagree with manifest for {output_video}")

    present = set(destination.glob("*/*/*.jpg"))
    expected = {target for _, target in pairs}
    if present - expected:
        raise ValueError(f"Unexpected JPGs in {destination}")
    for image, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(image, target)
        except FileExistsError:
            if not image.samefile(target):
                raise
    if len(pairs) != report["test_frames"] or set(destination.glob("*/*/*.jpg")) != expected:
        raise ValueError(f"Exported frames disagree with the test split for {destination}")
    return destination, len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    for report_path in parser.parse_args().reports:
        output, frames = export_report(report_path)
        print(f"{frames} JPGs verified at {output}", flush=True)
