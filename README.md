# Persona-AesMME

Persona-AesMME evaluates whether a multimodal agent can remember a person's aesthetic judgments and use earlier feedback to predict that person's response to unseen art and photography. The benchmark uses chronologically ordered forum histories for 100 users, represented by aliases.

## Code

| Component | Source |
| --- | --- |
| Native memory baselines and model-only runner | [experiments/forum_baselines/run.py](experiments/forum_baselines/run.py) |
| MAM v0.10 preference extraction and matching | [experiments/aesmme_aesthetic_memory/grounded_tool.py](experiments/aesmme_aesthetic_memory/grounded_tool.py) |
| MAM state and scoring | [mam.py](experiments/aesmme_aesthetic_memory/mam.py) · [score.py](experiments/aesmme_aesthetic_memory/score.py) |
| Classical computer vision baseline | [experiments/forum_baselines/classic_cv.py](experiments/forum_baselines/classic_cv.py) |

## Benchmark

| Task | Questions | Input and objective | Metrics |
| --- | ---: | --- | --- |
| Aesthetic recall | 647 | Recover a past judgment, rationale, comparison, or visual detail from the user's history | Accuracy |
| Binary preference prediction | 218 | Predict whether the user would respond positively or negatively to a held-out work or a specified aspect of it | Accuracy, Macro-F1, per-class recall |
| Four-image preference prediction | 31 | Choose the work matching the requested positive or negative preference from four held-out works | Accuracy |
| **Total** | **896** | 100 users, with separately evaluable recall and prediction splits | |

All questions are test items. Each prediction is linked to an earlier history snapshot, and later target opinions supply the candidate answer key. A subset of prediction histories includes documented editorial additions. Use the audit metadata to distinguish the edited inputs from the source material. The answer key represents the scored edition's candidate labels, some of which retain uncertainty about how well the earlier history supports a prediction.

The public repository contains the [benchmark metadata](data/benchmark.json), [recall index](data/recall_index.jsonl), [prediction index](data/prediction_index.jsonl), and a [three-question synthetic example](data/demo/) with generated images. The full forum text and media require redistribution review. The synthetic example supports pipeline checks and is excluded from benchmark scores.

The metadata and indexes describe the **2026-12-07** post-review edition. This edition updates prediction history evidence and keeps the 896 question IDs and candidate answers used by the previous scored edition. Use the dataset manifest checksums in `data/benchmark.json` to identify the matching package.

## Quick start

Use Python 3.10+ on Linux or macOS. The preflight and scoring commands use the Python standard library. The multimodal runner uses Pillow to prepare images.

```bash
git clone https://github.com/HUANGZHP/Persona-AesMME.git
cd Persona-AesMME
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Pillow

# Validate the public demo without making model calls.
python experiments/forum_baselines/run.py \
  --architecture model_only --dataset data/demo/dataset --output runs/demo
```

With a local OpenAI-compatible vision-language endpoint that supports JSON-schema responses, run inference and score the output. Replace `--model` with the identifier served by your endpoint. Our experiments used local Qwen2.5-VL-7B-Instruct.

```bash
python experiments/forum_baselines/run.py \
  --architecture model_only --dataset data/demo/dataset --output runs/demo \
  --base-url http://127.0.0.1:8000/v1 --model Qwen2.5-VL-7B-Instruct --execute

python experiments/aesmme_aesthetic_memory/score.py \
  --package data/demo --predictions runs/demo/predictions.json --baseline-only
```

If you have access to the full data package, extract it under `data/forum100`. Use `--dataset data/forum100/prediction/dataset` or `--dataset data/forum100/recall/dataset`, then give the corresponding split root to the scorer. The scorer requires complete question coverage. Use a fresh output directory for each configuration and `--resume` for an interrupted run with the same inputs and settings.

## Data format

Each split has a `dataset/model_inputs_en/<user_id>.json` file per user, with a user alias, timestamped histories, and questions. Each question links to one snapshot through `history_id`. The ordered post content supports text, images, and quoted or formatted content. Image paths are relative to the user JSON file and point into `dataset/media/`.

The model runner reads only `dataset/`. Scoring joins predictions to `evaluation_private/gold.jsonl` and `evaluation_private/review_status.jsonl` by question ID. For an extracted full split, run `shasum -a 256 -c SHA256SUMS` from its `dataset/` directory to verify the inputs.

## MAM and memory baselines

Modular Aesthetic Memory (MAM) organizes a user's own opinions into colour and light, composition, subject and expression, and style and technique. MAM v0.10 rechecks concrete positive and negative judgments against the user's own historical sentences, retaining qualifiers and exceptions. When the optional `get_aesthetic_preferences()` tool is called, it selects judgments specific to the question and applicable to the candidate work. Four-image questions use a shared set of independent visual observations across both arms. The two arms share the native retrieval result, and the tool arm reuses the baseline answer when no applicable preference is returned. Under v0.10 the recall arm reuses the baseline answer, so recall scores measure each architecture's native recall.

For paired evaluations, use `--architecture personavlm` or `--architecture m3agent` with `--with-mam-tool --mam-tool-version 0.10`. Score paired predictions with the same scoring command and omit `--baseline-only`. The runner also includes adapters for `amem`, `memos`, `memoryos`, and `mem0`. The [baseline setup notes](experiments/forum_baselines/README.md) describe the required upstream installations. An offline regression suite checks the data and tool boundaries.

```bash
python -m unittest discover -s experiments/aesmme_aesthetic_memory -p test_mam.py
```
