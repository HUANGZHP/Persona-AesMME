"""Latest official Mem0 SDK with its native V3 additive and hybrid retrieval pipeline."""
import json
import os
from pathlib import Path
import sys

from .common import (ANSWER_CONTRACT_VERSION, answer_contract, answer_response_format, IMAGE_PATTERN, original_string,
                     task_messages, WORKSPACE, write_json)


def verify_bm25(store):
    if not store._has_bm25_slot or store._get_bm25_encoder() is None:
        raise RuntimeError("Prepare native fastembed Qdrant/bm25 before execution; refusing degraded hybrid search")
    vector = store._encode_bm25("warm red photography")
    if vector is None or not vector.indices:
        raise RuntimeError("Native BM25 sparse encoder failed its runtime check")


def answer_template(config):
    template = original_string(WORKSPACE / config["benchmark_source_dir"] /
        "benchmarks/locomo/prompts.py", "ANSWER_GENERATION_PROMPT")
    # LoCoMo's fixed 2022-2024 calendar assumptions do not apply to this synthetic dataset.
    start, end = template.index("## Step 5: TEMPORAL GROUNDING"), template.index("## Step 6:")
    return (template[:start] + "## Step 5: TEMPORAL GROUNDING\n"
        "History is ordered by synthetic session and turn markers. No observed calendar dates "
        "are available. Use only the supplied history order and explicit statements; do not "
        "interpret storage timestamps as event dates or invent dates.\n\n" + template[end:]).replace(
            'Work through Steps 1-7, then give your final answer after "ANSWER:".',
            "Work through Steps 1-7 internally, then follow the benchmark output contract.")


class Mem0Adapter:
    def __init__(self, config, api, state_dir, namespace, dataset, cache, memory=None):
        self.config, self.api, self.dataset, self.cache = config, api, dataset, cache
        self.state_dir, self.namespace = Path(state_dir), namespace
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sources = {}
        if memory is None:
            import importlib.metadata
            if importlib.metadata.version("mem0ai") != config["distribution_version"]:
                raise RuntimeError("Install the locked official mem0ai version in a separate environment")
            os.environ["MEM0_TELEMETRY"] = "False"
            os.environ["MEM0_DIR"] = str(self.state_dir / "sdk_home")
            os.environ.setdefault("FASTEMBED_CACHE_PATH", str(WORKSPACE / "models/fastembed"))
            source = WORKSPACE / config["source_dir"]
            sys.path.insert(0, str(source))
            import spacy
            if not spacy.util.is_package("en_core_web_sm"):
                raise RuntimeError("Prepare the native en_core_web_sm NLP model before execution; automatic downloads are disabled")
            from mem0 import Memory
            import mem0
            if not Path(mem0.__file__).resolve().is_relative_to(source.resolve()):
                raise RuntimeError("Imported Mem0 does not match the locked source")
            from mem0.utils.spacy_models import get_nlp_full, get_nlp_lemma
            if get_nlp_full() is None or get_nlp_lemma() is None:
                raise RuntimeError("Native spaCy models failed to load; refusing degraded entity/BM25 retrieval")
            provider = config.get("embedding_provider", "openai")
            dimension = config.get("embedding_dimension", 1536)
            if provider == "huggingface":
                if not config.get("variant") or not config.get("embedding_model_path"):
                    raise ValueError("Local embeddings require an explicit variant and local checkpoint path")
                embedding_config = {"model": config["embedding_model_path"], "embedding_dims": dimension,
                    "model_kwargs": {"device": "cpu", "local_files_only": True}}
            elif provider == "openai":
                embedding_config = {"model": config["embedding_model"], "embedding_dims": dimension,
                    "api_key": api.key, "openai_base_url": api.base_url}
            else:
                raise ValueError("Unsupported explicit embedding provider")
            native_config = {
                "version": "v1.1", "history_db_path": str(self.state_dir / "history.sqlite"),
                "custom_instructions": config["temporal_grounding_instructions"],
                "llm": {"provider": "openai", "config": {"model": config["llm_model"],
                    "temperature": config["temperature"], "api_key": api.key,
                    "openai_base_url": api.base_url}},
                "embedder": {"provider": provider, "config": embedding_config},
                "vector_store": {"provider": "qdrant", "config": {
                    "path": str(self.state_dir / "qdrant"), "collection_name": namespace,
                    "embedding_model_dims": dimension}},
            }
            memory = Memory.from_config(native_config)
            verify_bm25(memory.vector_store)
            # Native additive extraction, batch embedding and entity linking use these
            # two providers. The default SDK profile does not configure a reranker.
            memory.llm.client = api
            if provider == "openai":
                memory.embedding_model.client = api
            else:
                if memory.embedding_model.model.get_sentence_embedding_dimension() != dimension:
                    raise ValueError("Local embedding dimension does not match native vector store")
                write_json(self.state_dir / "local_embedding.json", {"provider": provider,
                    "model": config["embedding_model"], "checkpoint": config["embedding_model_path"],
                    "dimension": dimension, "device": "cpu", "variant": config["variant"],
                    "external_embedding_api_calls": 0})
            if memory.reranker is not None:
                raise RuntimeError("Default latest-SDK profile requires native rerank=False")
        self.memory = memory

    def ingest(self, sessions):
        for session in sessions:
            messages = self.cache.session_messages(session)
            for offset in range(0, len(messages), 2):
                batch = messages[offset:offset + 2]
                ids = set(IMAGE_PATTERN.findall("\n".join(m["content"] for m in batch)))
                result = self.memory.add(batch, user_id=self.namespace, infer=True,
                    metadata={"session_id": session["session_id"], "session_seq": session["session_seq"],
                              "image_ids": sorted(ids), "observed_timestamp": None})
                for item in result.get("results", []):
                    if item.get("event") == "DELETE":
                        self.sources.pop(item["id"], None)
                    else:
                        self.sources.setdefault(item["id"], set()).update(ids)
                write_json(self.state_dir / "source_image_bindings.json",
                           {k: sorted(v) for k, v in self.sources.items()})

    def retrieve(self, query):
        result = self.memory.search(query, filters={"user_id": self.namespace},
            top_k=self.config["retrieval_limit"], threshold=self.config["search_threshold"],
            rerank=self.config["rerank"])
        ids = set()
        for item in result.get("results", []):
            ids.update(self.sources.get(item["id"], set()))
            ids.update(item.get("metadata", {}).get("image_ids", []))
        return {"context": json.dumps(result, ensure_ascii=False), "source_image_ids": sorted(ids),
                "native_result": result, "retrieval_query": query}

    def answer(self, question, retrieved):
        task, visual = task_messages(self.dataset, question, retrieved["context"],
            retrieved["source_image_ids"], self.config["max_history_images"])
        prompt = answer_template(self.config).format(
            memories=retrieved["context"], question=question["prompt"])
        contract = answer_contract(question["task"])
        raw = self.api.complete([{"role": "system", "content": prompt + "\n\n" + contract}, task],
            temperature=self.config["temperature"], response_format=answer_response_format(question["task"]))
        return raw, {**visual, "original_answer_prompt_source": self.config["benchmark_source_dir"] +
            "/benchmarks/locomo/prompts.py:ANSWER_GENERATION_PROMPT",
            "answer_prompt_adaptation": "Synthetic-order grounding and shared JSON benchmark output contract",
            "answer_output_contract": contract, "answer_response_format": "json_schema",
            "answer_output_contract_version": ANSWER_CONTRACT_VERSION}

    def close(self):
        # Access the cached field; entity_store's property would create a new store.
        for store in [getattr(self.memory, "vector_store", None), getattr(self.memory, "_entity_store", None)]:
            client = getattr(store, "client", None)
            if client is not None and hasattr(client, "close"):
                client.close()
        db = getattr(self.memory, "db", None)
        if db is not None and hasattr(db, "close"):
            db.close()
