"""Builds the PhysionTest-Core manifest: pairs each model-facing video with its
binary contact label (from stimuli/stimulus_names_and_labels.csv, extracted from
the physics-benchmarking-neurips2021 repo).

Per the Physion README, `mp4s-redyellow` is the video variant meant to be shown
to models (agent object consistently red, patient object consistently yellow),
so that is what this manifest points to.
"""
import csv
import os
from dataclasses import dataclass

from config import STOP_SECONDS_BY_SCENARIO

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PHYSION_DIR = os.path.join(DATA_DIR, "Physion")
LABELS_CSV = os.path.join(DATA_DIR, "stimulus_names_and_labels.csv")


@dataclass
class Item:
    stim_id: str
    scenario: str
    video_path: str
    label: bool  # True = agent contacts patient zone
    stop_seconds: float  # video playback should be truncated here to avoid outcome leakage


def _redyellow_filename(stim_id: str) -> str:
    """mp4s-redyellow filenames insert '-redyellow' before the trailing _NNNN index."""
    prefix, _, suffix = stim_id.rpartition("_")
    return f"{prefix}-redyellow_{suffix}_img.mp4"


def load_manifest() -> list[Item]:
    with open(LABELS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    items = []
    missing = []
    for row in rows:
        stim_id = row["stim_ID"]
        scenario = row["scenario"]
        scenario_dir = scenario.capitalize()
        video_path = os.path.join(
            PHYSION_DIR, scenario_dir, "mp4s-redyellow", _redyellow_filename(stim_id)
        )
        if not os.path.isfile(video_path):
            missing.append(video_path)
            continue
        items.append(
            Item(
                stim_id=stim_id,
                scenario=scenario,
                video_path=video_path,
                label=(row["label"] == "True"),
                stop_seconds=STOP_SECONDS_BY_SCENARIO[scenario],
            )
        )

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} videos referenced in the labels CSV were not found on disk, "
            f"e.g. {missing[0]}"
        )
    return items


if __name__ == "__main__":
    manifest = load_manifest()
    n_true = sum(item.label for item in manifest)
    print(f"Loaded {len(manifest)} items ({n_true} True / {len(manifest) - n_true} False)")
    print("Example:", manifest[0])
