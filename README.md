# Physion VLM Benchmark

How do inference-time techniques affect the **accuracy** and **latency** of vision-language models at predicting physical outcomes?

This script tests chain-of-thought and other prompting methods on the [Physion](https://github.com/cogtoolslab/physics-benchmarking-neurips2021) `PhysionTest-Core` set, using your own OpenAI API key. The model sees frames from the start of a simulated video and predicts **Yes** or **No**: will the red object end up touching the yellow object or zone?

The set has 1,200 videos across 8 scenarios (collide, contain, dominoes, drape, drop, link, roll, support), 150 each, half Yes and half No.

## Methods

| `--condition` | What the model gets | Calls per video |
|---|---|---|
| `zero_shot` | Query frames and the question (baseline) | 1 |
| `cot` | Same, plus an instruction to reason step by step | 1 |
| `few_shot` | One Yes and one No example from the same scenario, then the query | 1 |
| `cot_few_shot` | The two examples, plus step-by-step reasoning that compares against them | 1 |
| `self_consistency` | The `cot` prompt sampled 3 times, majority vote | 1 request, 3 samples |

The examples contain frames and the correct answer only, with no written reasoning. They are never part of the evaluated videos.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/LeonSpeed7/physion-vlm-benchmark.git
cd physion-vlm-benchmark
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Add your API key

```bash
cp .env.local.example .env.local
```

Open `.env.local` and set `OPENAI_API_KEY=` to your key. The file is gitignored. Never commit it.

### Download the data

The dataset is not included in this repo. Download the labels file and the videos (about 270 MB) from the Physion authors:

```bash
mkdir -p data
curl -L -o data/stimulus_names_and_labels.csv https://raw.githubusercontent.com/cogtoolslab/physics-benchmarking-neurips2021/fd02f3f12f940c6689a7122e270e4923681024cf/stimuli/stimulus_names_and_labels.csv
curl -L -o data/Physion.zip https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com/Physion.zip
unzip -q data/Physion.zip -d data
```

You should end up with paths like `data/Physion/Collide/mp4s-redyellow/`. If the unzipped folders are nested differently, move them to match. Check with:

```bash
python src/dataset.py
```

It should report 1200 items (600 True / 600 False).

## Run a test

**This makes paid API calls.** Start small:

```bash
python src/eval.py --model gpt-4o --condition cot --n_frames 4 --limit 16
```

Compare methods by changing only `--condition`:

```bash
python src/eval.py --model gpt-4o --condition cot_few_shot --n_frames 4 --limit 264
```

| Flag | Meaning |
|---|---|
| `--model` | `gpt-4o`, `gpt-4.1`, `gpt-5.6-luna`, `gpt-5.6-sol`. The method comparisons were developed on `gpt-4o`; other models may need parameter changes. |
| `--condition` | One of the methods above |
| `--n_frames` | Frames sampled per video. The default is 1; use 4 for motion. |
| `--limit` | Number of videos, split evenly across scenarios. Omit to run them all. |
| `--exclude_scenarios` | Scenarios to skip, e.g. `--exclude_scenarios drape roll` |

As a rough guide with `gpt-4o` and 4 frames, few-shot calls use about 3,300 to 3,400 input tokens each, because they include 12 images.

## Output

Each run writes a timestamped JSON file to `outputs/eval_runs/`:

- **`summary`**: accuracy, accuracy with unparsed answers counted as wrong, average latency, total tokens, and a per-scenario breakdown
- **`results`**: for each video, the label, prediction, latency, raw model output and token usage

## Experimental controls

All values are in [`src/config.py`](src/config.py).

- The same seed gives the same videos in the same order for every method.
- Single-sample methods use temperature 0 and a fixed API seed. `self_consistency` uses temperature 0.7.
- Output is capped at 256 tokens.
- Frames are evenly spaced over the first 1.5 s of each video (1.0 s for drop), following the stop times in the Physion human-experiment code, so the outcome is not shown.

## Test your own CoT prompt

Edit `COT_QUESTION` or `COT_FEW_SHOT_QUESTION` in [`src/prompts.py`](src/prompts.py), then run `cot` or `cot_few_shot`. `self_consistency` uses `COT_QUESTION` too. Run outputs do not store the prompt text, so keep a note of which version produced which file.

## Limitations

- **Results vary between runs.** OpenAI models are not fully deterministic, even at temperature 0. Repeat runs before drawing conclusions.
- **Small samples are noisy.** With about 33 videos per scenario, differences of several points can be chance.
- **Long reasoning can be cut off** at the 256-token cap. Raise `MAX_TOKENS_OPENAI` in `src/config.py` if you see this.
- **Answer parsing:** the script looks for "yes" or "no" in the last line, then falls back to the whole reply. A cut-off reply can therefore be scored from a word in its reasoning. Replies with both words or neither are unparsed.

## Optional: browse the dataset

After downloading the data:

```bash
python src/build_viewer_data.py
python -m http.server 7824
```

Then open <http://localhost:7824/viewer/index.html>. For the trimmed-video views, install [ffmpeg](https://ffmpeg.org) and run `python src/trim_videos.py`.

## Credit

Dataset: Bear et al., *Physion: Evaluating Physical Prediction from Vision in Humans and Machines*, NeurIPS 2021 Datasets and Benchmarks ([paper](https://arxiv.org/abs/2106.08261), [code and data](https://github.com/cogtoolslab/physics-benchmarking-neurips2021)).
