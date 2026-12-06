"""Latest BAI-LAB Memoryos public core, with native updates, retrieval and prompts."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import sys
import threading
import types

from .common import ANSWER_CONTRACT_VERSION, answer_contract, answer_response_format, digest, task_messages, WORKSPACE, write_json

_COMPONENT_CACHE = {}


def import_original(name):
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return importlib.import_module(name)
    finally:
        sys.dont_write_bytecode = previous


def load_original(config, api):
    key = (config["source_dir"], config.get("embedding_model_path"), id(api))
    if key in _COMPONENT_CACHE:
        return _COMPONENT_CACHE[key]
    source = WORKSPACE / config["source_dir"] / "memoryos-pypi"
    # The official flat source uses relative imports inside updater methods.
    # Give it an isolated package namespace without editing or copying source.
    name = "_aesmme_native_memoryos_" + digest(list(key))[:16]
    package = types.ModuleType(name)
    package.__path__ = [str(source)]
    package.__package__ = name
    sys.modules[name] = package
    utils = import_original(name + ".utils")
    native_client = utils.OpenAIClient

    class AuditedClient(native_client):
        def __init__(self, api_key, base_url=None, max_workers=5):
            self.api_key, self.base_url, self.client = api_key, base_url, api
            self.executor = ThreadPoolExecutor(max_workers=max_workers)
            self._lock = threading.Lock()

    utils.OpenAIClient = AuditedClient
    from sentence_transformers import SentenceTransformer
    checkpoint = config.get("embedding_model_path") or config["embedding_model"]
    encoder = SentenceTransformer(checkpoint, device="cpu", local_files_only=True)
    if encoder.get_sentence_embedding_dimension() != 384:
        raise ValueError("Native MiniLM embedding requires 384 dimensions")
    # Seed the official cache so native embedding/normalization uses local CPU
    # weights, including updater's bare get_embedding(text) call.
    for model in ["all-MiniLM-L6-v2", config["embedding_model"]]:
        for kwargs in [{}, {"device": "cpu", "local_files_only": True}]:
            cache_key = json.dumps({"model_name": model, **kwargs}, sort_keys=True)
            utils._model_cache[cache_key] = encoder
    core = import_original(name + ".memoryos")
    _COMPONENT_CACHE[key] = core.Memoryos
    return core.Memoryos


class MemoryOSAdapter:
    def __init__(self, config, api, state_dir, namespace, dataset, cache, memory=None):
        self.config, self.api, self.namespace = config, api, namespace
        self.dataset, self.cache, self.state_dir = dataset, cache, Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if memory is None:
            cls = load_original(config, api)
            memory = cls(user_id=namespace, assistant_id=namespace + "_assistant",
                openai_api_key=api.key, openai_base_url=api.base_url,
                data_storage_path=str(self.state_dir), llm_model=config["llm_model"],
                short_term_capacity=config["stm_capacity"], mid_term_capacity=config["mtm_capacity"],
                long_term_knowledge_capacity=config["ltm_knowledge_capacity"],
                retrieval_queue_capacity=config["retrieval_limit"],
                mid_term_heat_threshold=config["heat_threshold"],
                mid_term_similarity_threshold=config["topic_similarity_threshold"],
                embedding_model_name="all-MiniLM-L6-v2",
                embedding_model_kwargs={"device": "cpu", "local_files_only": True})
        self.memory = memory

    def ingest(self, sessions):
        provenance = []
        for session in sessions:
            messages = self.cache.session_messages(session)
            for offset in range(0, len(messages), 2):
                batch = messages[offset:offset + 2]
                if len(batch) != 2 or [m["role"] for m in batch] != ["user", "assistant"]:
                    raise ValueError("Native Memoryos requires user/assistant dialogue pairs")
                marker = f"synthetic_session_{session['session_seq']:03d}_turn_{offset // 2 + 1:03d}"
                self.memory.add_memory(user_input=batch[0]["content"], agent_response=batch[1]["content"],
                    timestamp=marker)
                # Native meta_data is currently ignored; preserve evidence separately.
                provenance.append({"timestamp_marker": marker, "session_id": session["session_id"],
                    "session_seq": session["session_seq"], "observed_timestamp": None})
        write_json(self.state_dir / "ingestion_provenance.json", provenance)

    def retrieve(self, query):
        result = self.memory.retriever.retrieve_context(user_query=query, user_id=self.namespace,
            segment_similarity_threshold=self.config["segment_threshold"],
            page_similarity_threshold=self.config["page_threshold"],
            knowledge_threshold=self.config["knowledge_threshold"],
            top_k_sessions=self.config["top_k_sessions"], top_k_knowledge=self.config["top_k_knowledge"])
        context = json.dumps({"retrieval": result, "short_term": self.memory.short_term_memory.get_all(),
            "user_profile": self.memory.get_user_profile_summary()}, ensure_ascii=False)
        return {"context": context, "native_result": result, "source_image_ids": [], "retrieval_query": query}

    def answer(self, question, retrieved):
        task, visual = task_messages(self.dataset, question, retrieved["context"],
            max_history_images=self.config["max_history_images"])
        memory, api = self.memory, self.api
        original_client, original_retriever, original_add = memory.client, memory.retriever, memory.add_memory
        answer_prompts = {}

        class TaskClient:
            def chat_completion(self, model, messages, temperature=0.7, max_tokens=2000):
                answer_prompts.update(original_system_prompt=messages[0]["content"],
                                      original_user_prompt=messages[1]["content"])
                constrained = [dict(message) for message in messages]
                constrained[0]["content"] += "\n\n" + answer_contract(question["task"])
                return api.chat_completion(model, constrained + [task], temperature, max_tokens,
                    response_format=answer_response_format(question["task"]))

        # Native answer formatter uses the already retrieved context exactly once.
        # Test questions and generated answers must not become future support memory.
        memory.client = TaskClient()
        memory.retriever = types.SimpleNamespace(retrieve_context=lambda **kwargs: retrieved["native_result"])
        memory.add_memory = lambda *args, **kwargs: None
        try:
            raw = memory.get_response(question["prompt"])
        finally:
            memory.client, memory.retriever, memory.add_memory = original_client, original_retriever, original_add
        return raw, {**visual, **answer_prompts, "test_turn_written_to_memory": False,
                     "answer_output_contract": answer_contract(question["task"]), "answer_response_format": "json_schema",
                     "answer_output_contract_version": ANSWER_CONTRACT_VERSION}

    def close(self):
        client = getattr(self.memory, "client", None)
        if client is not None and hasattr(client, "shutdown"):
            client.shutdown()
