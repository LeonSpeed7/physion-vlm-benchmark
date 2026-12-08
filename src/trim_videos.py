"""Physically trims every PhysionTest-Core video to its pre-outcome cutoff length
(data/physion_manifest.csv's cutoff_frame, computed from src/dataset.py's
STOP_SECONDS_BY_SCENARIO) and writes the trimmed mp4s under data/Physion_trimmed/,
mirroring the original data/Physion/ directory structure. Frame-accurate re-encode
via ffmpeg (-frames:v N), not a keyframe-aligned stream copy, so the exact cutoff
frame is respected.
"""
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MANIFEST_CSV = os.path.join(DATA_DIR, "physion_manifest.csv")
TRIMMED_DIR = os.path.join(DATA_DIR, "Physion_trimmed")


def trim_one(src_rel: str, cutoff_frame: int) -> tuple[str, bool, str]:
    src = os.path.join(PROJECT_ROOT, src_rel)
    dst = os.path.join(TRIMMED_DIR, os.path.relpath(src_rel, "data/Physion"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst):
        return src_rel, True, "skipped (exists)"

    n_frames = cutoff_frame + 1
    cmd = [
        "ffmpeg", "-y", "-i", src,
        "-frames:v", str(n_frames),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
        "-loglevel", "error",
        dst,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return src_rel, False, result.stderr.strip()[-300:]
    return src_rel, True, "ok"


def main():
    with open(MANIFEST_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    jobs = []
    for row in rows:
        cutoff_frame = int(row["cutoff_frame"])
        jobs.append((row["video_redyellow"], cutoff_frame))
        jobs.append((row["video_original"], cutoff_frame))

    print(f"Trimming {len(jobs)} video files ({len(rows)} items x 2 variants)...")
    n_ok = 0
    n_fail = 0
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        futures = [pool.submit(trim_one, src, cf) for src, cf in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            src_rel, ok, msg = fut.result()
            if ok:
                n_ok += 1
            else:
                n_fail += 1
                print(f"FAILED: {src_rel}: {msg}")
            if i % 200 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] ok={n_ok} fail={n_fail}")

    print(f"\nDone. {n_ok} ok, {n_fail} failed. Output: {TRIMMED_DIR}")


if __name__ == "__main__":
    main()
