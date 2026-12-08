"""Eval loop: for a given model + prompting condition, run over a set of items,
record prediction + per-item latency, and compute accuracy.

Usage:
    python eval.py --model gpt-4o --condition cot --n_frames 4 --limit 16
"""
import argparse
import json
import os
import random
import time

from dotenv import load_dotenv

from config import ALL_SCENARIOS, FEW_SHOT_N_PER_CLASS, SELF_CONSISTENCY_N, SEED
from dataset import load_manifest
from frames import extract_frames
from prompts import build_messages, parse_answer

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env.local"), override=True)

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "eval_runs")

MODEL_REGISTRY = {
    "gpt-4o": lambda: __import__("models.openai_vlm", fromlist=["OpenAIVLM"]).OpenAIVLM(model="gpt-4o"),
    "gpt-4.1": lambda: __import__("models.openai_vlm", fromlist=["OpenAIVLM"]).OpenAIVLM(model="gpt-4.1"),
    "gpt-5.6-luna": lambda: __import__("models.openai_vlm", fromlist=["OpenAIVLM"]).OpenAIVLM(model="gpt-5.6-luna"),
    "gpt-5.6-sol": lambda: __import__("models.openai_vlm", fromlist=["OpenAIVLM"]).OpenAIVLM(model="gpt-5.6-sol"),
}

# FEW_SHOT_N_PER_CLASS, SELF_CONSISTENCY_N: see src/config.py (single source of truth for all
# control/hyperparameter values). Few-shot exemplars are scenario-matched (not one fixed global
# pair) since a demonstration from an unrelated scenario (e.g. showing "drape" examples for a
# "collide" query) doesn't transfer well -- different scenarios have very different dynamics.


def majority_vote(votes: list) -> bool | None:
    """Majority vote over a list of True/False/None votes. Ties or all-None -> None
    (treated the same as any other unparsed prediction downstream)."""
    parsed = [v for v in votes if v is not None]
    if not parsed:
        return None
    n_true = sum(parsed)
    n_false = len(parsed) - n_true
    if n_true == n_false:
        return None
    return n_true > n_false


def _shuffled_scenario_pool(manifest, excluded_scenarios, seed):
    """Groups manifest items by active (non-excluded) scenario, each shuffled independently via
    random.Random(f"{seed}:{scenario}") -- a scenario's order depends only on (seed, scenario),
    never on which OTHER scenarios happen to be active in a given run.

    select_eval_items() and pick_few_shot_examples() both call this SAME function so they agree
    on ordering: eval items are drawn from the FRONT of each scenario's list, few-shot exemplars
    from the TAIL, guaranteeing they never overlap and every condition evaluates on identical
    items (see both functions' docstrings).
    """
    by_scenario = {}
    for item in manifest:
        if item.scenario in excluded_scenarios:
            continue
        by_scenario.setdefault(item.scenario, []).append(item)

    scenarios = sorted(by_scenario.keys())
    if not scenarios:
        raise ValueError("No scenarios remain after applying --exclude_scenarios")

    for s in scenarios:
        random.Random(f"{seed}:{s}").shuffle(by_scenario[s])
    return by_scenario, scenarios


def pick_few_shot_examples(manifest, n_frames, excluded_scenarios=frozenset(), seed=SEED):
    """Returns (examples_by_scenario, held_out_ids).

    examples_by_scenario[scenario] is a list of (frames, timestamps, label) tuples:
    FEW_SHOT_N_PER_CLASS True exemplars + FEW_SHOT_N_PER_CLASS False exemplars, scenario-matched.

    Exemplars are picked from the TAIL of that scenario's seeded shuffle order (see
    _shuffled_scenario_pool), scanning backward for the last True and last False item -- never
    from the front, where select_eval_items() draws its eval quota. This guarantees exemplars
    and eval items can never overlap (as long as quota + 2*FEW_SHOT_N_PER_CLASS <= pool size,
    checked in select_eval_items), so zero_shot/cot/self_consistency/few_shot evaluate on
    exactly the same items -- not just mostly the same.
    """
    by_scenario, scenarios = _shuffled_scenario_pool(manifest, excluded_scenarios, seed)

    examples_by_scenario = {}
    held_out_ids = set()
    for scenario in scenarios:
        items = by_scenario[scenario]
        true_tail = [i for i in reversed(items) if i.label is True][:FEW_SHOT_N_PER_CLASS]
        false_tail = [i for i in reversed(items) if i.label is False][:FEW_SHOT_N_PER_CLASS]
        examples = []
        for item in true_tail + false_tail:
            frames, timestamps = extract_frames(
                item.video_path,
                n_frames=n_frames,
                max_seconds=item.stop_seconds,
                return_timestamps=True,
            )
            examples.append((frames, timestamps, item.label))
            held_out_ids.add(item.stim_id)
        examples_by_scenario[scenario] = examples

    return examples_by_scenario, held_out_ids


def select_eval_items(manifest, excluded_scenarios, limit, seed, held_out_ids=frozenset()):
    """Stratified item selection: every active (non-excluded) scenario gets as equal a share
    of `limit` as possible. If limit isn't evenly divisible by the number of active scenarios,
    the remainder is spread across as FEW scenarios as possible (e.g. limit=62 over 6 scenarios
    -> 4 scenarios get 10 items, 2 (randomly chosen, seeded) get 11).

    Items are drawn from the FRONT of each scenario's seeded order (see _shuffled_scenario_pool);
    few-shot's held-out exemplars sit at the TAIL of that same order (pick_few_shot_examples), so
    they can never overlap -- zero_shot/cot/self_consistency/few_shot evaluate on exactly the
    same items for a given seed/limit/excluded_scenarios, not just mostly the same.
    """
    by_scenario, scenarios = _shuffled_scenario_pool(manifest, excluded_scenarios, seed)

    for s in scenarios:
        by_scenario[s] = [item for item in by_scenario[s] if item.stim_id not in held_out_ids]

    if not limit:
        eval_items = [item for s in scenarios for item in by_scenario[s]]
        random.Random(f"{seed}:interleave:{','.join(scenarios)}").shuffle(eval_items)
        return eval_items

    n_scenarios = len(scenarios)
    base = limit // n_scenarios
    remainder = limit % n_scenarios
    # Which scenarios get the "+1" bonus inherently depends on the active scenario set (n_scenarios
    # changes with exclusions), so this alone doesn't need to be exclusion-invariant like the
    # per-scenario item order above -- it's seeded off the active set for reproducibility only.
    bonus_rng = random.Random(f"{seed}:bonus:{','.join(scenarios)}")
    bonus_scenarios = set(bonus_rng.sample(scenarios, remainder)) if remainder else set()

    eval_items = []
    for s in scenarios:
        quota = base + (1 if s in bonus_scenarios else 0)
        available = by_scenario[s]
        if len(available) < quota:
            raise ValueError(
                f"Scenario '{s}' has only {len(available)} available items but needs {quota} "
                f"for a balanced --limit {limit} split across {n_scenarios} scenarios."
            )
        eval_items.extend(available[:quota])

    random.Random(f"{seed}:interleave:{','.join(scenarios)}").shuffle(eval_items)
    return eval_items


def run_eval(
    model_key: str,
    condition: str,
    n_frames: int,
    limit: int | None,
    seed: int = SEED,
    excluded_scenarios: tuple = (),
):
    manifest = load_manifest()
    excluded_scenarios = frozenset(excluded_scenarios)

    examples_by_scenario, held_out_ids = (None, set())
    if condition in ("few_shot", "cot_few_shot"):
        examples_by_scenario, held_out_ids = pick_few_shot_examples(
            manifest, n_frames, excluded_scenarios, seed
        )

    # Stratified selection: equal share of `limit` per active scenario (remainder spread across
    # as few scenarios as possible). Held-out few-shot exemplars are filtered out only after
    # shuffling, so zero_shot/cot/self_consistency/few_shot stay comparable -- see
    # select_eval_items() docstring.
    eval_items = select_eval_items(manifest, excluded_scenarios, limit, seed, held_out_ids)

    model = MODEL_REGISTRY[model_key]()
    print(f"Setting up {model.name}...")
    t0 = time.time()
    model.load()
    print(f"Model ready in {time.time() - t0:.1f}s")

    results = []
    n_correct = 0
    n_parsed = 0
    for i, item in enumerate(eval_items):
        frames, timestamps = extract_frames(
            item.video_path,
            n_frames=n_frames,
            max_seconds=item.stop_seconds,
            return_timestamps=True,
        )
        few_shot_examples = (
            examples_by_scenario.get(item.scenario)
            if condition in ("few_shot", "cot_few_shot")
            else None
        )
        messages = build_messages(condition, frames, timestamps, few_shot_examples)

        n_samples = SELF_CONSISTENCY_N if condition == "self_consistency" else 1

        t0 = time.time()
        raw_outputs = model.generate(messages, n_samples=n_samples)
        latency_s = time.time() - t0

        votes = [parse_answer(text) for text in raw_outputs]
        prediction = majority_vote(votes) if n_samples > 1 else votes[0]
        correct = prediction == item.label if prediction is not None else None
        if prediction is not None:
            n_parsed += 1
            n_correct += int(correct)

        results.append(
            {
                "stim_id": item.stim_id,
                "scenario": item.scenario,
                "label": item.label,
                "prediction": prediction,
                "correct": correct,
                "latency_s": latency_s,
                "raw_outputs": raw_outputs,
                "votes": votes,
                # OpenAI-specific (None if the model wrapper does not report it) -- if this value changes between
                # runs with identical params, that's OpenAI's own signal that their backend
                # shifted under you, which is what actually breaks determinism (seed or not).
                "openai_system_fingerprint": getattr(model, "last_system_fingerprint", None),
                # OpenAI-specific (None if the model wrapper does not report it) -- straight from OpenAI's own
                # response.usage, not estimated.
                "token_usage": getattr(model, "last_usage", None),
            }
        )
        status = "?" if prediction is None else ("OK" if correct else "X")
        print(
            f"[{i+1}/{len(eval_items)}] {item.stim_id} label={item.label} "
            f"pred={prediction} ({status}) latency={latency_s:.2f}s"
        )

    accuracy = n_correct / n_parsed if n_parsed else float("nan")
    # Unparsed predictions treated as incorrect (denominator = every item, not just parsed
    # ones) -- a stricter accuracy number that doesn't let truncated/unparseable responses get
    # silently excluded from the count.
    accuracy_unparsed_as_wrong = n_correct / len(results) if results else float("nan")
    avg_latency = sum(r["latency_s"] for r in results) / len(results) if results else float("nan")

    by_scenario = {}
    latencies_by_scenario = {}
    tokens_by_scenario = {}
    for r in results:
        s = by_scenario.setdefault(
            r["scenario"], {"correct": 0, "wrong": 0, "unparsed": 0, "total": 0}
        )
        s["total"] += 1
        if r["prediction"] is None:
            s["unparsed"] += 1
        elif r["correct"]:
            s["correct"] += 1
        else:
            s["wrong"] += 1
        latencies_by_scenario.setdefault(r["scenario"], []).append(r["latency_s"])
        if r["token_usage"] is not None:
            tokens_by_scenario.setdefault(r["scenario"], []).append(r["token_usage"])
    for scenario, s in by_scenario.items():
        parsed = s["correct"] + s["wrong"]
        s["accuracy"] = s["correct"] / parsed if parsed else float("nan")
        s["accuracy_unparsed_as_wrong"] = s["correct"] / s["total"] if s["total"] else float("nan")
        lats = latencies_by_scenario[scenario]
        s["latency"] = sum(lats) / len(lats) if lats else float("nan")
        toks = tokens_by_scenario.get(scenario)
        if toks:
            s["avg_input_tokens"] = sum(t["input_tokens"] for t in toks) / len(toks)
            s["avg_output_tokens"] = sum(t["output_tokens"] for t in toks) / len(toks)
        s["summary"] = f"{s['wrong']}/{parsed} wrong" if parsed else f"0/{s['total']} parsed"
    by_scenario = dict(sorted(by_scenario.items()))

    all_tokens = [r["token_usage"] for r in results if r["token_usage"] is not None]
    total_input_tokens = sum(t["input_tokens"] for t in all_tokens) if all_tokens else None
    total_output_tokens = sum(t["output_tokens"] for t in all_tokens) if all_tokens else None

    summary = {
        "model": model.name,
        "condition": condition,
        "n_frames": n_frames,
        "excluded_scenarios": sorted(excluded_scenarios),
        "n_items": len(results),
        "n_parsed": n_parsed,
        "n_unparsed": len(results) - n_parsed,
        "accuracy": accuracy,
        "accuracy_unparsed_as_wrong": accuracy_unparsed_as_wrong,
        "avg_latency_s": avg_latency,
        # Straight from OpenAI's own response.usage, not estimated.
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "by_scenario": by_scenario,
    }

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    # Timestamped so reruns with identical params (e.g. re-testing determinism) never
    # silently overwrite a previous run's raw data -- needed to diff which items flipped.
    run_ts = time.strftime("%Y%m%dT%H%M%S")
    out_path = os.path.join(
        OUTPUTS_DIR, f"{model_key}_{condition}_f{n_frames}_n{len(results)}_{run_ts}.json"
    )
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    print("\n=== Summary ===")
    for k, v in summary.items():
        if k == "by_scenario":
            continue
        print(f"{k}: {v}")
    print("by_scenario:")
    for scenario, s in by_scenario.items():
        print(
            f"  {scenario}: {s['summary']} (accuracy={s['accuracy']:.2f}, "
            f"latency={s['latency']:.2f}s, unparsed={s['unparsed']})"
        )
    print(f"Saved results to {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), required=True)
    parser.add_argument(
        "--condition",
        choices=["zero_shot", "cot", "self_consistency", "few_shot", "cot_few_shot"],
        required=True,
    )
    parser.add_argument("--n_frames", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--exclude_scenarios",
        nargs="+",
        choices=ALL_SCENARIOS,
        default=[],
        help="Scenarios to leave out of this run entirely (e.g. --exclude_scenarios drape roll). "
        "Remaining scenarios are still evaluated with an equal (or as-equal-as-possible) share "
        "of --limit each.",
    )
    args = parser.parse_args()

    # Seed is intentionally fixed (not a CLI flag, see src/config.py::SEED) -- every run must
    # draw from the same shuffled item order so different models/conditions are always comparable.
    run_eval(
        args.model,
        args.condition,
        args.n_frames,
        args.limit,
        seed=SEED,
        excluded_scenarios=tuple(args.exclude_scenarios),
    )
