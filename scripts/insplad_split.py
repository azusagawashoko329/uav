"""Audit and freeze the five InsPLAD train/test manifests."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

DATA_ROOT = Path("/data1/data8tb/liangyuxuan/dataset/InsPLAD_Dataset/unsupervised_anomaly_detection")
OFFICIAL = {
    "glass-insulator": (2298, {"good": 581, "missingcap": 90}),
    "lightning-rod-suspension": (462, {"good": 117, "rust": 50}),
    "polymer-insulator-upper-shackle": (935, {"good": 235, "rust": 102}),
    "vari-grip": (477, {"good": 114, "nest": 63, "rust": 48}),
    "yoke-suspension": (4834, {"good": 1207, "rust": 49}),
}
CAPTURE = re.compile(r"^(.+?_DJI_[0-9]+(?:\s*\([0-9]+\))?)_", re.IGNORECASE)
FIELDS = ("image", "capture", "condition", "label", "size_bytes", "sha256")
VARIANTS = {"pt_rd": "PT-RD", "hap_rd": "HAP-RD", "hap_rd_lite_q4": "HAP-RD-Lite"}
SEEDS = (42, 43, 44)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def image_rows(root, folder):
    rows = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() != ".jpg" or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unexpected dataset entry: {path}")
        capture = CAPTURE.match(path.name)
        if not capture:
            raise ValueError(f"Cannot identify the source photograph: {path}")
        rows.append({"image": path.relative_to(root).as_posix(), "capture": capture.group(1).casefold(),
                     "condition": folder.name, "label": int(folder.name != "good"),
                     "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    return rows


def prepare(data_root, output, *, keep_official_split=False):
    root = data_root.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for category, (train_count, test_counts) in OFFICIAL.items():
        category_dir = root / category
        train_dirs = {entry.name for entry in (category_dir / "train").iterdir()}
        test_dirs = {entry.name for entry in (category_dir / "test").iterdir()}
        if train_dirs != {"good"} or test_dirs != test_counts.keys():
            raise ValueError(f"Unexpected official split folders: {category_dir}")
        original_train = image_rows(root, category_dir / "train/good")
        test = [row for condition in sorted(test_counts)
                for row in image_rows(root, category_dir / "test" / condition)]
        if len(original_train) != train_count or Counter(row["condition"] for row in test) != test_counts:
            raise ValueError(f"Official image counts differ for {category}")
        test_captures = {row["capture"] for row in test}
        test_hashes = {row["sha256"] for row in test}
        train, excluded = [], []
        overlap = Counter()
        for row in original_train:
            reasons = []
            if row["capture"] in test_captures:
                reasons.append("same_source_photo")
            if row["sha256"] in test_hashes:
                reasons.append("identical_file")
            reason = "+".join(reasons)
            if reason:
                overlap[reason] += 1
            if reason and not keep_official_split:
                excluded.append({**row, "reason": reason})
            else:
                train.append(row)
        paths = {name: output / category / f"{name}.csv" for name in ("train", "test", "excluded")}
        write_csv(paths["train"], FIELDS, train)
        write_csv(paths["test"], FIELDS, test)
        write_csv(paths["excluded"], (*FIELDS, "reason"), excluded)
        results[category] = {
            "official_train": train_count, "train": len(train),
            "excluded_train": len(excluded), "exclusion_reasons": dict(Counter(row["reason"] for row in excluded)),
            "observed_train_overlap_with_test": dict(overlap),
            "shared_capture_groups_before_filtering": len({row["capture"] for row in original_train} & test_captures),
            "test_by_condition": test_counts, "test": len(test),
            "files": {name: {"path": path.relative_to(output).as_posix(), "sha256": sha256(path)}
                      for name, path in paths.items()},
        }
        print(category, f"train {train_count} -> {len(train)}", f"test {len(test)}",
              results[category]["exclusion_reasons"], flush=True)
    atomic_json(output / "audit.json", {
        "dataset": "Ins", "data_root": str(root), "categories": results,
        "capture_id": "File-name prefix through DJI number and optional parenthesized capture suffix, case-folded.",
        "policy": ("Preserve the complete official train/good and test splits. Record overlaps without filtering."
                   if keep_official_split else
                   "Preserve the full official test split. Within each independently trained category, exclude "
                   "normal training images sharing a source photograph or byte SHA-256 with any test image."),
        "limitation": "The archive does not provide verified tower or flight identities for group-level disjointness.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--keep-official-split", action="store_true")
    args = parser.parse_args()
    prepare(args.data_root, args.output, keep_official_split=args.keep_official_split)
