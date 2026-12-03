"""Assemble ordered DA test heatmap JPGs into one MP4 and GIF per video."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

FPS = 15
GIF_WIDTH = 480


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_jobs(workspace):
    index = workspace / "Visualization" / "da_index.csv"
    with index.open(newline="") as file:
        for row in csv.DictReader(file):
            report_file = Path(row["manifest"])
            report = json.loads((workspace / report_file).read_text())
            experiment = report_file.parents[1]
            config = json.loads((workspace / experiment / "config.json").read_text())
            if report["phase"] != "full" or report["split"] != "test":
                raise ValueError(f"Expected full test heatmaps in {report_file}")
            videos = report["renderings"][config["rendering"]["calibration"]]["videos"]
            if len(videos) != int(row["videos"]):
                raise ValueError(f"Video inventory disagrees with {report_file}")
            for video, inputs in sorted(videos.items()):
                sequence, number = Path(video).parts
                sequence_number = sequence.removeprefix("sequence")
                if sequence_number == sequence or not sequence_number.isdecimal() or not number.isdecimal():
                    raise ValueError(f"Invalid sequence or video name in {report_file}: {video}")
                scene = row["scene"]
                yield {
                    "key": f"{row['model']}/{scene}/{video}", "model": row["model"], "scene": scene,
                    "video": video, "seed": int(row["seed"]), "report": report_file.as_posix(),
                    "test_split_fingerprint": report["test_split_fingerprint"],
                    "experiment": experiment.as_posix(), "jpg_dir": (Path(row["output"]) / video).as_posix(),
                    "stem": f"{scene}_s{sequence_number}{number}", "input": inputs,
                }


def encode(ffmpeg, frames, mp4, gif):
    filters = (
        "[0:v]split=2[m][g];[m]format=yuv420p[mp4];"
        f"[g]scale=w='min(iw,{GIF_WIDTH})':h=-1:flags=lanczos,setsar=1,split[g1][g2];"
        "[g1]palettegen=stats_mode=diff[palette];"
        "[g2][palette]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle[gif]"
    )
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-filter_complex_threads", "2",
        "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-threads", "2", "-i", "pipe:0",
        "-filter_complex", filters,
        "-map", "[mp4]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-threads", "2", "-movflags", "+faststart", str(mp4),
        "-map", "[gif]", "-c:v", "gif", "-loop", "0", str(gif),
    ]
    digest = hashlib.sha256()
    size = 0
    with tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=stderr) as process:
            try:
                with process.stdin as stream:
                    for path in frames:
                        image = path.read_bytes()
                        stream.write(image)
                        digest.update(f"{path.name}:{hashlib.sha256(image).hexdigest()}\n".encode())
                        size += len(image)
            except BrokenPipeError:
                pass
            code = process.wait()
        if code:
            stderr.seek(0)
            raise RuntimeError(f"FFmpeg exited with code {code}: {stderr.read().decode(errors='replace').strip()}")
    return size, digest.hexdigest()


def count_frames(ffmpeg, path):
    input_options = ["-ignore_loop", "1"] if path.suffix == ".gif" else []
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-nostats", "-progress", "pipe:1",
         *input_options, "-i", str(path), "-map", "0:v:0", "-c:v", "copy", "-f", "null", "-"],
        check=True, capture_output=True, text=True,
    )
    return int(next(line.partition("=")[2] for line in reversed(result.stdout.splitlines()) if line.startswith("frame=")))


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def assemble(workspace, job, ffmpeg, run_id):
    jpg_dir = workspace / job["jpg_dir"]
    local = workspace / job["experiment"] / "visualizations" / run_id / job["scene"] / job["video"]
    names = [job["stem"] + suffix for suffix in (".mp4", ".gif")]
    for name in names:
        target = jpg_dir / name
        if target.exists() and (not (local / name).is_file() or not target.samefile(local / name)):
            raise FileExistsError(f"Output exists at {target}")
    if local.exists():
        result = json.loads((local / "clip.json").read_text())
        if result["job"] != job or any(file_sha256(workspace / item["path"]) != item["sha256"]
                                      for item in result["outputs"]):
            raise ValueError(f"Existing output differs from the recorded run in {local}")
    else:
        frames = sorted(jpg_dir.glob("*.jpg"), key=lambda path: int(path.stem))
        expected = job["input"]
        if len(frames) != expected["frames"]:
            raise ValueError(f"Expected {expected['frames']} JPGs in {jpg_dir}; found {len(frames)}")
        local.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".encode-", dir=local.parent) as temporary:
            staged = Path(temporary) / "clip"
            staged.mkdir()
            size, digest = encode(ffmpeg, frames, *(staged / name for name in names))
            if (size, digest) != (expected["size_bytes"], expected["sha256"]):
                raise ValueError(f"Input JPGs differ from the rendering manifest in {jpg_dir}")
            outputs = []
            for name in names:
                path = staged / name
                count = count_frames(ffmpeg, path)
                if count != len(frames):
                    raise ValueError(f"Expected {len(frames)} media frames; found {count} in {name}")
                outputs.append({
                    "path": (local / name).relative_to(workspace).as_posix(),
                    "export_path": (jpg_dir / name).relative_to(workspace).as_posix(),
                    "size_bytes": path.stat().st_size, "sha256": file_sha256(path), "frames": count,
                })
            result = {"job": job, "outputs": outputs}
            (staged / "clip.json").write_text(json.dumps(result, indent=2) + "\n")
            staged.rename(local)
    for name in names:
        source, target = local / name, jpg_dir / name
        try:
            os.link(source, target)
        except FileExistsError:
            if not source.samefile(target):
                raise
    return result


def build_batch(workspace, ffmpeg, run_id, jobs, workers):
    def run_job(job):
        started = utc_now()
        try:
            result = {**assemble(workspace, job, ffmpeg, run_id), "status": "completed"}
        except Exception as exc:
            result = {"job": job, "status": "failed", "error": str(exc)}
        return {**result, "run_id": run_id, "started_at": started, "ended_at": utc_now(),
                "fps": FPS, "gif_max_width": GIF_WIDTH}

    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(run_job, job) for job in jobs]
        for future in as_completed(pending):
            result = future.result()
            job = result["job"]
            failures += result["status"] == "failed"
            log = workspace / job["experiment"] / "logs" / f"media_{run_id}.jsonl"
            with log.open("a") as file:
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"{result['status']} {job['key']}: {result.get('error', job['input']['frames'])}", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--video", action="append", help="Limit to Model/Scene/sequenceN/NN; repeat for several")
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    jobs = list(read_jobs(workspace))
    if args.video:
        selected = set(args.video)
        jobs = [job for job in jobs if job["key"] in selected]
        if {job["key"] for job in jobs} != selected:
            parser.error("Video selection does not match the rendering inventory")
    jobs.sort(key=lambda job: -job["input"]["frames"])
    print(f"{len(jobs)} clips, {FPS} fps, GIF max width {GIF_WIDTH}px", flush=True)
    with (workspace / "Visualization" / ".heatmap_media.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return bool(build_batch(workspace, args.ffmpeg, args.run_id, jobs, args.workers))


if __name__ == "__main__":
    raise SystemExit(main())
