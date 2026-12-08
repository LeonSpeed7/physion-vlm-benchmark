"""Extracts a configurable number of evenly-spaced frames from a video as PIL Images."""
import cv2
from PIL import Image


def extract_frames(
    video_path: str,
    n_frames: int = 1,
    max_seconds: float | None = None,
    return_timestamps: bool = False,
):
    """Extract n_frames evenly spaced frames (first frame included) from video_path.

    n_frames=1 returns just the first frame.

    max_seconds, if given, caps sampling to frames within the first max_seconds of the clip
    (converted using the video's own fps) -- used to avoid showing frames past the point where
    the physical outcome is already resolved. Has no effect when n_frames=1, since that already
    only ever takes frame index 0.

    return_timestamps: if True, returns (frames, timestamps_s) instead of just frames --
    timestamps_s gives each returned frame's time in seconds from the start of the clip, so
    prompts can tell the model how much time separates frames (needed to reason about speed).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if total <= 0:
        cap.release()
        raise IOError(f"Video has no readable frames: {video_path}")

    last_frame = total - 1
    if max_seconds is not None:
        last_frame = min(last_frame, round(max_seconds * fps) - 1)

    if n_frames == 1:
        indices = [0]
    else:
        n = min(n_frames, last_frame + 1)
        indices = [round(i * last_frame / (n - 1)) for i in range(n)]

    frames = []
    timestamps = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb))
        timestamps.append(idx / fps)

    cap.release()
    if not frames:
        raise IOError(f"Failed to read any frames from: {video_path}")
    if return_timestamps:
        return frames, timestamps
    return frames


if __name__ == "__main__":
    from dataset import load_manifest

    item = load_manifest()[0]
    frames = extract_frames(item.video_path, n_frames=4)
    print(f"stim_id={item.stim_id} label={item.label}")
    print(f"Extracted {len(frames)} frames, size={frames[0].size}, mode={frames[0].mode}")
    out_path = "../outputs/example_frame0.png"
    frames[0].save(out_path)
    print(f"Saved first frame to {out_path}")
