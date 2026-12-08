"""Downloads the Physion PhysionTest-Core videos (about 270 MB) and labels from the Physion
authors and arranges them the way src/dataset.py expects:

    data/stimulus_names_and_labels.csv
    data/Physion/<Scenario>/mp4s-redyellow/*.mp4

Usage:
    python download_data.py
"""
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
PHYSION_DIR = os.path.join(DATA_DIR, "Physion")
LABELS_CSV = os.path.join(DATA_DIR, "stimulus_names_and_labels.csv")
ZIP_PATH = os.path.join(DATA_DIR, "Physion.zip")

# Pinned to one commit: the seeded item order depends on the row order of this file.
LABELS_URL = (
    "https://raw.githubusercontent.com/cogtoolslab/physics-benchmarking-neurips2021/"
    "fd02f3f12f940c6689a7122e270e4923681024cf/stimuli/stimulus_names_and_labels.csv"
)
LABELS_SHA256 = "b62791a59978f929ca89ea4f58fe7314899d19810588f9bad0708294651c87f2"
VIDEOS_URL = "https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com/Physion.zip"

SCENARIOS = ["Collide", "Contain", "Dominoes", "Drape", "Drop", "Link", "Roll", "Support"]


def download(url: str, dst: str) -> None:
    """Downloads to a temporary name first, so an interrupted download is never reused."""

    def progress(blocks, block_size, total):
        if total > 0:
            done = min(blocks * block_size, total)
            print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, dst + ".part", progress)
    print()
    os.replace(dst + ".part", dst)


def get_labels() -> None:
    if not os.path.isfile(LABELS_CSV):
        download(LABELS_URL, LABELS_CSV)
    with open(LABELS_CSV, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != LABELS_SHA256:
        sys.exit(f"{LABELS_CSV} does not match the expected file. Delete it and run again.")


def missing_scenarios() -> list[str]:
    return [
        s for s in SCENARIOS
        if not os.path.isdir(os.path.join(PHYSION_DIR, s, "mp4s-redyellow"))
    ]


def get_videos() -> None:
    if not missing_scenarios():
        print("Videos already present.")
        return
    if not os.path.isfile(ZIP_PATH):
        download(VIDEOS_URL, ZIP_PATH)

    print("Unzipping...")
    with tempfile.TemporaryDirectory(dir=DATA_DIR) as tmp:
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(tmp)
        # Find each scenario folder wherever the zip nests it, and normalize its capitalization.
        for path, dirs, _ in os.walk(tmp):
            name = os.path.basename(path).capitalize()
            if "__MACOSX" in path or name not in SCENARIOS or "mp4s-redyellow" not in dirs:
                continue
            target = os.path.join(PHYSION_DIR, name)
            if not os.path.isdir(os.path.join(target, "mp4s-redyellow")):
                shutil.copytree(path, target, dirs_exist_ok=True)

    if missing_scenarios():
        sys.exit(f"The zip did not contain these scenarios: {', '.join(missing_scenarios())}")


def check_dataset() -> None:
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from dataset import load_manifest

    items = load_manifest()
    n_true = sum(item.label for item in items)
    print(f"Ready: {len(items)} videos ({n_true} True / {len(items) - n_true} False)")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    get_labels()
    get_videos()
    check_dataset()
