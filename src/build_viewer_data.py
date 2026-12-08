"""Generates:
  - viewer/data.json: consumed by the local HTML dataset viewer (viewer/index.html)
  - data/physion_manifest.csv: same rows, for pandas (pd.read_csv) or other tooling

Both list {stim_id, scenario, label, video paths (relative to project root)}.
"""
import csv
import json
import os

import cv2

from dataset import PHYSION_DIR, load_manifest

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
VIEWER_DIR = os.path.join(PROJECT_ROOT, "viewer")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

FIELDNAMES = [
    "stim_id",
    "scenario",
    "label",
    "video_original",
    "video_redyellow",
    "video_original_trimmed",
    "video_redyellow_trimmed",
    "total_frames",
    "fps",
    "stop_seconds",
    "cutoff_frame",
]


def trimmed_path(relpath: str) -> str:
    """data/Physion/<...> -> data/Physion_trimmed/<...> (see src/trim_videos.py)."""
    return relpath.replace("data/Physion/", "data/Physion_trimmed/", 1)


def video_meta(path: str) -> tuple[int, float]:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return total, fps


def relpath_from_root(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), os.path.abspath(PROJECT_ROOT))


def build_rows():
    manifest = load_manifest()
    rows = []
    for item in manifest:
        scenario_dir = item.scenario.capitalize()
        orig_video = os.path.join(
            PHYSION_DIR, scenario_dir, "mp4s", f"{item.stim_id}_img.mp4"
        )
        total_frames, fps = video_meta(item.video_path)
        cutoff_frame = min(total_frames - 1, round(item.stop_seconds * fps) - 1)
        video_original_rel = relpath_from_root(orig_video).replace(os.sep, "/")
        video_redyellow_rel = relpath_from_root(item.video_path).replace(os.sep, "/")
        rows.append(
            {
                "stim_id": item.stim_id,
                "scenario": item.scenario,
                "label": item.label,
                "video_original": video_original_rel,
                "video_redyellow": video_redyellow_rel,
                "video_original_trimmed": trimmed_path(video_original_rel),
                "video_redyellow_trimmed": trimmed_path(video_redyellow_rel),
                "total_frames": total_frames,
                "fps": fps,
                "stop_seconds": item.stop_seconds,
                "cutoff_frame": cutoff_frame,
            }
        )
    return rows


def main():
    rows = build_rows()

    os.makedirs(VIEWER_DIR, exist_ok=True)
    json_path = os.path.join(VIEWER_DIR, "data.json")
    with open(json_path, "w") as f:
        json.dump(rows, f)
    print(f"Wrote {len(rows)} rows to {json_path}")

    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, "physion_manifest.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
