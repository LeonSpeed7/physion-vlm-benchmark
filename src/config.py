"""Single source of truth for every control/hyperparameter value used across eval.py and the
model wrappers. Everything here is imported, not re-defined elsewhere -- to audit whether two
runs are a fair comparison, this is the one file to check.
"""

# --- Dataset / sampling control ---
SEED = 0  # Fixed, not exposed as a CLI flag. Every model/condition shuffles the manifest
          # identically, so they always draw from the same item order (see eval.py::run_eval).

STOP_SECONDS_BY_SCENARIO = {
    "collide": 1.5,
    "contain": 1.5,
    "dominoes": 1.5,
    "drape": 1.5,
    "drop": 1.0,
    "link": 1.5,
    "roll": 1.5,
    "support": 1.5,
}  # Pre-outcome truncation cutoff per scenario, in seconds. Sourced from the original paper's
   # human-experiment code (experiments/<scenario>_pilot/js/setup.js `stop:` value in
   # cogtoolslab/physics-benchmarking-neurips2021) -- not a heuristic. Same for every model.

ALL_SCENARIOS = sorted(STOP_SECONDS_BY_SCENARIO.keys())

# --- Prompting condition control ---
FEW_SHOT_N_PER_CLASS = 1  # Exemplars per class (True/False) per scenario for the few_shot
                           # condition (2 total per scenario). Scenario-matched to the query item.
                           # Pinned to the TAIL of that scenario's seeded shuffle order (see
                           # eval.py::pick_few_shot_examples), never overlapping with eval items,
                           # which are drawn from the front of that same order.

SELF_CONSISTENCY_N = 3  # Samples per item for the self_consistency condition, combined via
                         # majority vote (ties/all-unparsed -> None, same as any unparsed answer).

# --- Generation control (temperature) ---
# zero_shot / cot / few_shot (n_samples=1) use deterministic decoding -- identical across every
# model, so differences between conditions reflect the prompt, not sampling
# noise. self_consistency (n_samples>1) needs non-zero temperature, since identical greedy
# samples would make majority voting meaningless.
TEMPERATURE_SINGLE_SAMPLE = 0.0
TEMPERATURE_MULTI_SAMPLE = 0.7

# --- Per-model max output tokens ---
# Not exposed as a CLI flag. Fixed per model class; same value regardless of condition, so a
# model's own token budget doesn't change between e.g. its zero_shot and cot runs.
MAX_TOKENS_OPENAI = 256

# --- Reproducibility ---
# OpenAI's request-level `seed` param (distinct from SEED above, which controls data sampling).
# temperature=0 alone is NOT sufficient for OpenAI models -- their backend has documented
# floating-point batching nondeterminism even at temperature=0 (observed directly: repeated
# identical `cot` runs swung 52-64% accuracy). `seed` asks for "best effort" determinism; it is
# NOT a 100% guarantee per OpenAI's own docs.
OPENAI_SEED = 0
