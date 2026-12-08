# Native baseline setup

The forum runner uses each baseline's native memory and retrieval logic. It shares a local VLM answer format across baselines and exposes MAM as an optional tool. It reads the English model-ready inputs only. Install the upstream code and weights independently.

- **M3-Agent** uses the upstream repository and a local `all-mpnet-base-v2` embedding checkpoint. Set `native_repo` and `embedding_path` in a JSON file and pass it via `--backend-options`. Install Sentence Transformers in the same environment as the runner.
- **PersonaVLM** uses its upstream package, local CLIP and text-embedding assets, and the upstream memory code. Set `source` to the upstream checkout and `model_transport` to `api` in your options JSON to use the same local VLM for supported memory model calls. The upstream checkout resolves its own checkpoints from its working directory.
- **A-MEM** accepts `native_repo` and `embedding_path` for the upstream implementation and a local embedding model.
- **MemOS, MemoryOS, and Mem0** use a separate storage adapter installation with native dependencies, checkpoint and service configuration. Set `memory3_root` to the prepared installation and `memory_profile` to its local profile as needed. MemOS also requires its local HTTP service. Upstream revisions are listed in [source_lock.json](../aesmme_memory3/source_lock.json).

Example options for M3-Agent, using paths on your own machine:

```json
{
  "native_repo": "/path/to/M3-Agent",
  "embedding_path": "/path/to/all-mpnet-base-v2"
}
```

With the upstream environment and local endpoint already running:

```bash
python experiments/forum_baselines/run.py \
  --architecture m3agent --backend-options m3-options.json \
  --dataset data/forum100/prediction/dataset --output runs/m3-prediction \
  --base-url http://127.0.0.1:8000/v1 --model Qwen2.5-VL-7B-Instruct \
  --with-mam-tool --mam-tool-version 0.13 --execute

python experiments/aesmme_aesthetic_memory/score.py \
  --package data/forum100/prediction --predictions runs/m3-prediction/predictions.json
```

MAM v0.13 uses the prediction candidate retrieval introduced in v0.11. It reviews the user's earlier comments in batches of up to six and checks whether the visual treatment and its conditions apply to the current image. Four-image questions check each candidate work separately. Prediction audits, including the retrieved passages and per-passage decisions, are stored under `mam_candidate_audit/` in the run directory.

Use a fresh output directory for each architecture and tool version. To reuse compatible evidence across runs, pass the same `--mam-cache` directory. The cache key includes the tool source, model endpoint, question, history, and image contents.
