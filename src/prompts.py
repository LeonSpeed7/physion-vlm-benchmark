"""Prompt construction for each prompting condition, and answer parsing.

Task framing: the model is shown frame(s) sampled from a Physion stimulus video
that stops before the outcome is resolved. It must predict whether the red
(agent) object will end up contacting the yellow (patient) object/zone.
"""
import re

BASE_QUESTION = (
    "You are shown frame(s) from a physics simulation video. The video stops "
    "before the outcome is known. There is a red object (the agent) and a "
    "yellow object or zone (the patient). Based on the motion and positions "
    "shown, will the red object end up touching the yellow object/zone?\n"
    "Across this dataset, roughly half of clips result in contact and half do "
    "not -- do not lean toward either answer without visual evidence."
)

QUESTION = BASE_QUESTION + "\nAnswer with exactly one word: Yes or No."

COT_QUESTION = (
    BASE_QUESTION + "\n"
    "First, briefly reason step by step about the objects' positions and motion using the "
    "frame timestamps given -- keep in mind that motion can accelerate (e.g. a tipping object "
    "can speed up rather than stay slow) and that an object leaving the frame may still be "
    "moving toward the target rather than away from it. Then on a new final line, answer with "
    "exactly one word: Yes or No."
)

COT_FEW_SHOT_QUESTION = (
    BASE_QUESTION + "\n"
    "Using the example videos above (each showing whether contact occurred) as a reference for "
    "what contact and no-contact look like in this scenario, reason step by step about the "
    "query video: estimate the red object's position and motion at each frame using the "
    "timestamps given, compare its trajectory pattern to the examples you just saw, and keep in "
    "mind that motion can accelerate (a tipping object can speed up rather than stay slow) and "
    "that an object leaving the frame may still be moving toward the target rather than away "
    "from it. Then on a new final line, answer with exactly only one word: Yes or No You cannot respond "
    "none or some form of that."
)

FEW_SHOT_PREAMBLE = (
    "Here are example predictions from similar physics simulation videos in the "
    "same scenario, each followed by their correct answer."
)


def _frame_content(frames, timestamps=None) -> list:
    """Builds [{"type":"text", "text":"Frame at t=0.00s:"}, {"type":"image", ...}, ...]
    when timestamps are given, so the model can reason about elapsed time between frames
    (needed to estimate speed) -- otherwise just the bare images."""
    content = []
    for i, img in enumerate(frames):
        if timestamps is not None:
            content.append({"type": "text", "text": f"Frame at t={timestamps[i]:.2f}s:"})
        content.append({"type": "image", "image": img})
    return content


def build_messages(condition: str, frames, timestamps=None, few_shot_examples=None):
    """Build a chat-style `messages` list for the given condition.

    condition: one of "zero_shot", "cot", "self_consistency", "few_shot", "cot_few_shot".
        "self_consistency" uses the exact same prompt as "cot" -- the difference is purely in
        how many times the caller samples the response and how those samples are combined (see
        eval.py), not in the prompt text itself. "cot_few_shot" combines "few_shot"'s exemplar
        block with a reasoning instruction that explicitly references those exemplars
        (COT_FEW_SHOT_QUESTION), rather than either QUESTION or plain COT_QUESTION.
    frames: list of PIL.Image for the query item
    timestamps: optional list of per-frame seconds-from-start, same length as frames
    few_shot_examples: list of (example_frames, example_timestamps, label_bool), required if
        condition is "few_shot" or "cot_few_shot". Should be scenario-matched to the query item
        by the caller.
    """
    content = []

    if condition in ("few_shot", "cot_few_shot"):
        if not few_shot_examples:
            raise ValueError(f"{condition} condition requires few_shot_examples")
        content.append({"type": "text", "text": FEW_SHOT_PREAMBLE})
        for ex_frames, ex_timestamps, ex_label in few_shot_examples:
            content.extend(_frame_content(ex_frames, ex_timestamps))
            answer = "Yes" if ex_label else "No"
            content.append({"type": "text", "text": f"Answer: {answer}"})
        content.append({"type": "text", "text": "Now, here is the video to predict:"})

    content.extend(_frame_content(frames, timestamps))

    if condition == "cot_few_shot":
        question = COT_FEW_SHOT_QUESTION
    elif condition in ("cot", "self_consistency"):
        question = COT_QUESTION
    else:
        question = QUESTION
    content.append({"type": "text", "text": question})

    return [{"role": "user", "content": content}]


_YES_RE = re.compile(r"\byes\b", re.IGNORECASE)
_NO_RE = re.compile(r"\bno\b", re.IGNORECASE)


def parse_answer(raw_text: str) -> bool | None:
    """Parse a yes/no prediction out of raw model output. Returns None if ambiguous.

    Looks at the last line first (useful for CoT outputs that reason then conclude),
    falling back to the whole text.
    """
    lines = [l.strip() for l in raw_text.strip().splitlines() if l.strip()]
    for text in ([lines[-1]] if lines else []) + [raw_text]:
        has_yes = bool(_YES_RE.search(text))
        has_no = bool(_NO_RE.search(text))
        if has_yes and not has_no:
            return True
        if has_no and not has_yes:
            return False
    return None
