"""One method per process; native memory lifecycle, public inference and atomic results."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import uuid

from .common import (ANSWER_CONTRACT_VERSION, AuditedAPI, digest, PACKAGE_ROOT, parse_prediction, PublicDataset,
                     VisualCache, WORKSPACE, write_json)


def verify_source(config):
    locks = json.loads((PACKAGE_ROOT / "source_lock.json").read_text())
    lock = locks[config["method"]]
    if config["source_dir"] != lock["source_dir"]:
        raise ValueError("Profile source does not match the locked official version")
    sources = [lock, *lock.get("additional_sources", [])]
    for source in sources:
        root = WORKSPACE / source["source_dir"]
        for relative, expected in source["files"].items():
            path = root / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Official source missing or changed: " + relative)
        for relative, target in source.get("symlinks", {}).items():
            path = root / relative
            if not path.is_symlink() or os.readlink(path) != target:
                raise ValueError("Official source symlink missing or changed: " + relative)
    if config.get("benchmark_source_dir") and config["benchmark_source_dir"] not in {s["source_dir"] for s in sources[1:]}:
        raise ValueError("Benchmark prompt source is not locked")
    return {"source_dir": lock["source_dir"], "source_snapshot": lock["source_snapshot"],
            "checked_files": sum(len(s["files"]) for s in sources), "lock_sha256": digest(lock),
            "software_policy": lock["software_policy"], "verified_at_utc": lock["verified_at_utc"],
            "additional_sources": [{"source_dir": s["source_dir"], "source_snapshot": s["source_snapshot"]} for s in sources[1:]],
            "paper_exact_reproduction": False}


def groups(questions):
    output = {}
    for question in questions:
        key = (question["user_id"], question["history_cutoff_session_seq"])
        output.setdefault(key, []).append(question)
    return output


def code_fingerprint():
    files = {str(p.relative_to(PACKAGE_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
             for folder in [PACKAGE_ROOT / "aesmme_memory", PACKAGE_ROOT / "prompts"]
             for p in folder.rglob("*") if p.is_file() and p.suffix in {".py", ".txt"}}
    # External baseline deployments can optionally supply local service launchers.
    for name in ["local_gateway.py", "configure_runtime.py", "run_ready.py", "launch_runtime.py"]:
        path = PACKAGE_ROOT / name
        if path.is_file():
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (PACKAGE_ROOT.parent / "aesmme_aesthetic_memory").glob("*.py"):
        files["mam/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest(files)


def make_adapter(method, *args):
    if method == "memos":
        from .memos_adapter import MemOSAdapter
        return MemOSAdapter(*args)
    if method == "memoryos":
        from .memoryos_adapter import MemoryOSAdapter
        return MemoryOSAdapter(*args)
    from .mem0_adapter import Mem0Adapter
    if sys.version_info < (3, 10):
        raise RuntimeError("The latest Mem0 SDK requires Python >=3.10; use its dedicated environment")
    return Mem0Adapter(*args)


def main(method, argv=None, factory=None, api_factory=AuditedAPI):
    parser = argparse.ArgumentParser(description=f"Official {method} adapter for Persona-AesMME")
    parser.add_argument("--dataset", type=Path, default=WORKSPACE / "outputs/Persona-AesMME_100_en_v1")
    parser.add_argument("--profile", type=Path, default=PACKAGE_ROOT / f"profiles/{method}.json")
    parser.add_argument("--visual-cache", type=Path, default=PACKAGE_ROOT / "visual_cache")
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / f"runs/{method}")
    parser.add_argument("--users", nargs="+", help="Public IDs, e.g. A002 A015")
    parser.add_argument("--split", choices=["development", "test"])
    parser.add_argument("--allow-visual-variant", action="store_true", help="Record reused visual-model/prompt variant")
    parser.add_argument("--resume", action="store_true", help="Skip only fully committed user/cutoff groups")
    parser.add_argument("--aesthetic-memory", choices=["mam"],
                        help="Opt-in evidence-bound modular memory; native Agent still answers")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--execute", action="store_true", help="Perform model calls and native memory operations")
    actions.add_argument("--dry-run", action="store_true", help="Validate public inputs/source; default, zero model calls")
    args = parser.parse_args(argv)
    config = json.loads(args.profile.read_text())
    if config["method"] != method:
        raise ValueError("Profile is for a different project")
    source = verify_source(config)
    dataset = PublicDataset(args.dataset)
    if args.users and set(args.users) - set(dataset.data["users"]):
        raise ValueError("Unknown public user ID")
    selected_users = {uid for uid, row in dataset.data["users"].items()
                      if (not args.users or uid in args.users) and (not args.split or row["split"] == args.split)}
    questions = [q for q in dataset.data["questions"] if q["user_id"] in selected_users]
    if not questions:
        raise ValueError("No selected questions")
    question_groups = groups(questions)
    aesthetic_variant = ({"name": "mam-0.1", "answer_route": "native_agent_with_memory_context",
                          "fit_test_labels": False, "native_retrieval_unchanged": True}
                         if args.aesthetic_memory else None)
    support = set().union(*(dataset.support_images(uid, cutoff) for uid, cutoff in question_groups))
    cache = VisualCache(args.visual_cache, dataset, config["visual_model"], args.allow_visual_variant)
    cache_info = cache.inspect(support)
    dependency_names = {"memos": [], "memoryos": ["numpy", "faiss", "sentence_transformers", "openai"],
                        "mem0": ["openai", "pydantic", "qdrant_client", "posthog", "pytz", "sqlalchemy", "spacy", "en_core_web_sm"]}[method]
    dependency_info = {name: importlib.util.find_spec(name) is not None for name in dependency_names}
    profile_model_settings = None
    if method == "memos" and os.getenv("AESMME_MEMOS_SERVICE_PROFILE"):
        profile = json.loads(Path(os.environ["AESMME_MEMOS_SERVICE_PROFILE"]).read_text())
        profile_model_settings = {k: profile.get(k) for k in
            ["reader_model", "embedding_model", "embedding_dimension", "reranker_model", "source_snapshot",
             "gateway_scope", "upstream_llm_snapshot", "native_failure_guard"]}
    inventory = {"method": method, "mode": "execute" if args.execute else "dry_run",
        "users": len(selected_users), "questions": len(questions),
        "tasks": dict(Counter(q["task"] for q in questions)), "history_images_needed": len(support),
        "source": source, "profile": config, "visual_cache": cache_info,
        "dependencies": dependency_info, "model_calls_during_preflight": 0,
        "python_version": sys.version.split()[0], "native_python_version_supported":
            sys.version_info >= (3, 10) if method == "mem0" else None,
        "inference_input_roots": ["public/", "media/"], "ground_truth_read": False,
        "dataset_public_sha256": digest(dataset.data), "selected_question_ids": [q["question_id"] for q in questions],
        "service_model_configuration": profile_model_settings,
        "service_internal_inference_verified": False if method == "memos" else None,
        "aesthetic_variant": aesthetic_variant}
    inventory["final_answer_contract"] = "shared strict JSON schema; parser validates complete ranking coverage"
    inventory["answer_output_contract_version"] = ANSWER_CONTRACT_VERSION
    write_json(args.output / "preflight.json", inventory)
    print(json.dumps({k: inventory[k] for k in ["method", "mode", "users", "questions", "tasks",
                      "history_images_needed", "dependencies", "model_calls_during_preflight"]}), flush=True)
    if not args.execute:
        return inventory
    if cache_info["missing"] or cache_info["invalid"]:
        raise ValueError("Prepare the frozen history-image descriptions before execution; see preflight.json")
    signature = digest({"public_inputs": dataset.data, "question_ids": [q["question_id"] for q in questions],
        "config": config, "source": source, "visual_cache": cache_info, "code": code_fingerprint(),
        "service_model_configuration": profile_model_settings,
        "aesthetic_variant": aesthetic_variant,
        "endpoint_digest": digest([os.getenv("AESMME_API_BASE") or os.getenv("OPENAI_BASE_URL"), os.getenv("MEMOS_URL")])})
    run_lock = (args.output / ".run.lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        run_lock.close()
        raise RuntimeError("Another process is writing this run directory") from None
    status_file = args.output / "protocol.json"
    if status_file.exists():
        old = json.loads(status_file.read_text())
        if not args.resume or old["signature"] != signature:
            run_lock.close()
            raise ValueError("Existing run requires --resume with exactly matching data, source and configuration")
    api = api_factory(args.output, config["llm_model"])
    protocol = {**inventory, "status": "running", "signature": signature,
                "expected_questions": len(questions), "completed_questions": 0,
                "paper_exact_reproduction": False, "started_at_unix": time.time()}
    write_json(status_file, protocol)
    predictions = {}
    try:
        for (uid, cutoff), user_questions in question_groups.items():
            group_dir = args.output / "users" / f"{uid}_cutoff_{cutoff}"
            commit = group_dir / "complete.json"
            if args.resume and commit.exists():
                completed = json.loads(commit.read_text())
                if completed["signature"] != signature or set(completed["predictions"]) != {q["question_id"] for q in user_questions}:
                    raise ValueError("Committed user group is inconsistent")
                for question in user_questions:
                    parse_prediction(json.dumps({"prediction": completed["predictions"][question["question_id"]]}), question["task"])
                predictions.update(completed["predictions"])
            else:
                # Rebuild incomplete groups in a fresh namespace; never replay writes
                # into old/shared memory or continue partly mutated retrieval state.
                namespace = "aes_" + digest([signature, uid, cutoff, uuid.uuid4().hex])[:24]
                state_dir = group_dir / "state" / namespace
                adapter = (factory or make_adapter)(method, config, api, state_dir, namespace, dataset, cache)
                user_predictions = {}
                try:
                    api.stage = f"{uid}:ingestion"
                    failures_before = api.failed_calls
                    adapter.ingest(dataset.sessions(uid, cutoff))
                    if args.aesthetic_memory:
                        sys.path.insert(0, str(PACKAGE_ROOT.parent))
                        from aesmme_aesthetic_memory.mam import AestheticMemory, MemoryAddon, dialogue_history
                        memory = AestheticMemory(uid, uid, dialogue_history(dataset, uid, cutoff))
                        memory.build(lambda messages: api.complete(messages, temperature=0,
                            response_format={"type": "json_object"}), config["llm_model"], state_dir / "mam_calls")
                        write_json(state_dir / "mam_state.json", memory.state())
                        write_json(state_dir / "mam_audit.json", memory.events)
                        api.stage = f"{uid}:preference_summary"
                        memory.summarize_preferences(api.complete, config["llm_model"],
                                                     state_dir / "preference_summary.json")
                        adapter = MemoryAddon(adapter, memory)
                    if api.failed_calls != failures_before:
                        raise RuntimeError("Native ingestion swallowed an API failure; group cannot be committed")
                    for question in user_questions:
                        api.stage = f"{question['question_id']}:retrieval"
                        failures_before = api.failed_calls
                        retrieved = adapter.retrieve(question["prompt"])
                        api.stage = f"{question['question_id']}:answer"
                        raw, answer_trace = adapter.answer(question, retrieved)
                        trace_path = group_dir / "traces" / (question["question_id"] + ".json")
                        trace = {"question_id": question["question_id"], "user_id": uid, "task": question["task"],
                                 "history_cutoff_session_seq": cutoff, "namespace": namespace,
                                 "raw_response": raw, **retrieved, **answer_trace, "parse_status": "pending"}
                        write_json(trace_path, trace)
                        if api.failed_calls != failures_before:
                            raise RuntimeError("Native retrieval/answer encountered an API failure")
                        try:
                            prediction = parse_prediction(raw, question["task"])
                        except ValueError as error:
                            write_json(trace_path, {**trace, "parse_status": "failed", "parse_error": str(error)})
                            raise
                        user_predictions[question["question_id"]] = prediction
                        write_json(trace_path, {**trace, "parse_status": "ok", "prediction": prediction})
                    write_json(commit, {"signature": signature, "namespace": namespace, "predictions": user_predictions})
                    predictions.update(user_predictions)
                finally:
                    adapter.close()
            protocol["completed_questions"] = len(predictions)
            write_json(status_file, protocol)
            export_predictions(args.output, questions, predictions)
            print(json.dumps({"method": method, "committed_user": uid, "completed": len(predictions),
                              "total": len(questions)}), flush=True)
        if set(predictions) != {q["question_id"] for q in questions}:
            raise ValueError("Final prediction coverage mismatch")
        protocol.update(status="complete", finished_at_unix=time.time())
    except Exception as error:
        protocol.update(status="failed", error_type=type(error).__name__, finished_at_unix=time.time())
        raise
    finally:
        write_json(status_file, protocol)
        run_lock.close()
    return protocol


def export_predictions(output, questions, predictions):
    path = Path(output) / "predictions.jsonl"
    text = "".join(json.dumps({"question_id": q["question_id"], "prediction": predictions[q["question_id"]]}) + "\n"
                   for q in questions if q["question_id"] in predictions)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)
