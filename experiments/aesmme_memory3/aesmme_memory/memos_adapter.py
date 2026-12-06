"""Official MemOS evaluation API client and original answer prompt."""
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import urllib.request
import uuid

from .common import (ANSWER_CONTRACT_VERSION, answer_contract, answer_response_format, IMAGE_PATTERN, digest, original_definitions,
                     original_string, task_messages, WORKSPACE, write_json)
from .model_policy import model_matches


class ServiceFailureGuard:
    """Fail closed on errors caught by native code, scoped to this service request."""
    def __init__(self, log_path=None, audit_url=None):
        self.log_path = Path(log_path or os.environ["AESMME_MEMOS_SERVICE_LOG"])
        self.audit_url = audit_url or os.environ["AESMME_MEMOS_GATEWAY_AUDIT"]

    def snapshot(self):
        stat = self.log_path.stat()
        with urllib.request.urlopen(self.audit_url, timeout=5) as response:
            counters = json.load(response)
        if counters.get("scope") != "memos" or "terminal_failures" not in counters or not counters.get("gateway_instance"):
            raise RuntimeError("MemOS gateway failure guard is unavailable")
        return {"inode": stat.st_ino, "offset": stat.st_size, "gateway": counters}

    def check(self, before, trace_id):
        after = self.snapshot()
        if after["inode"] != before["inode"] or after["offset"] < before["offset"]:
            raise RuntimeError("MemOS service log changed during request")
        if after["gateway"]["gateway_instance"] != before["gateway"]["gateway_instance"]:
            raise RuntimeError("MemOS gateway restarted during request")
        delta = after["gateway"]["terminal_failures"] - before["gateway"]["terminal_failures"]
        with self.log_path.open("rb") as file:
            file.seek(before["offset"])
            lines = file.read(after["offset"] - before["offset"]).decode(errors="replace").splitlines()
        matched = [line for line in lines if line.startswith(trace_id + " |")]
        if not matched:
            raise RuntimeError("MemOS request trace is missing from the service log")
        errors = [line for line in matched if " - ERROR - " in line or " - CRITICAL - " in line]
        evidence = {"trace_id": trace_id, "matched_log_lines": len(matched), "native_error_lines": len(errors),
                    "native_error_sha256": [digest(line) for line in errors], "gateway_terminal_failure_delta": delta,
                    "gateway_instance": after["gateway"]["gateway_instance"]}
        if errors or delta != 0:
            error = RuntimeError("MemOS native pipeline caught a failure; request cannot be committed")
            error.guard_evidence = evidence
            raise error
        return evidence


class ServiceRequests:
    def __init__(self, api, guard=None):
        self.api, self.guard = api, guard or ServiceFailureGuard()
        self.timeout = int(os.getenv('AESMME_MEMOS_REQUEST_TIMEOUT', '180'))
        if not 1 <= self.timeout <= 1800:
            raise ValueError('MemOS synchronous request timeout is outside the declared bound')

    def request(self, method, url, data, headers):
        body = json.loads(data)
        if url.endswith("/product/add"):
            # Current MemOS defaults to async ingestion. Use its supported synchronous
            # mode so evaluation cannot race the scheduler; memory logic stays native.
            body["async_mode"] = "sync"
        started = time.monotonic()
        row = {"kind": "memos_service", "operation": url.rsplit("/", 1)[-1],
               "input_sha256": digest(body), "stage": self.api.stage, "timeout_seconds": self.timeout}
        try:
            trace_id = uuid.uuid4().hex
            row["trace_id"] = trace_id
            before = self.guard.snapshot()
            clean_headers = {k: v for k, v in headers.items() if v is not None
                             and k.lower() not in {"g-trace-id", "x-trace-id", "trace-id"}}
            clean_headers["x-trace-id"] = trace_id
            request = urllib.request.Request(url, method=method, data=json.dumps(body).encode(),
                                            headers=clean_headers)
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = response.read().decode()
                status = response.status
            parsed = json.loads(text)
            if parsed.get("code", 200) != 200:
                raise ValueError("MemOS returned a business error")
            row["native_failure_guard"] = self.guard.check(before, trace_id)
            row["status"] = "ok"
            return SimpleNamespace(status_code=status, text=text)
        except Exception as error:
            self.api.failed_calls += 1
            row.update(status="failed", error_type=type(error).__name__)
            if hasattr(error, "guard_evidence"):
                row["native_failure_guard"] = error.guard_evidence
            raise RuntimeError("MemOS service request failed; see redacted audit") from None
        finally:
            row["elapsed_seconds"] = time.monotonic() - started
            self.api.record(row)


class MemOSAdapter:
    def __init__(self, config, api, state_dir, namespace, dataset, cache, client=None):
        self.config, self.api, self.namespace = config, api, namespace
        self.dataset, self.cache, self.state_dir = dataset, cache, Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sources = {}
        if client is None:
            if not os.getenv("MEMOS_URL"):
                raise ValueError("Set MEMOS_URL for the dedicated MemOS service")
            profile_path = os.getenv("AESMME_MEMOS_SERVICE_PROFILE")
            if not profile_path:
                raise ValueError("Set AESMME_MEMOS_SERVICE_PROFILE to the service model configuration snapshot")
            profile = json.loads(Path(profile_path).read_text())
            if profile.get("reader_model") != config["llm_model"]:
                raise ValueError("MemOS reader model differs from the configured project model")
            if (not profile.get("embedding_model") or not profile.get("source_snapshot")
                    or any("REPLACE" in str(v) for v in profile.values())):
                raise ValueError("Service profile must name its embedding and source snapshot")
            lock = json.loads((Path(__file__).resolve().parents[1] / "source_lock.json").read_text())["memos"]
            if profile["source_snapshot"] != lock["source_snapshot"]:
                raise ValueError("MemOS service must use the locked official source snapshot")
            if (profile.get("gateway_scope") != "memos" or not model_matches(
                    config["llm_model"], profile.get("upstream_llm_snapshot"))):
                raise ValueError("MemOS service requires scoped auditing and the pinned project-model snapshot")
            # Only save a whitelist of model settings; credential-bearing service env files are never copied.
            write_json(self.state_dir / "service_models.json", {k: profile.get(k) for k in
                ["reader_model", "embedding_model", "embedding_dimension", "reranker_model", "source_snapshot",
                 "gateway_scope", "upstream_llm_snapshot", "native_failure_guard"]})
            namespace_dict = {"os": os, "json": json, "requests": ServiceRequests(api)}
            original_definitions(WORKSPACE / config["source_dir"] / "evaluation/scripts/utils/client.py",
                                 ["MemosApiClient"], namespace_dict)
            client = namespace_dict["MemosApiClient"]()
        self.client = client

    def ingest(self, sessions):
        for session in sessions:
            messages = self.cache.session_messages(session)
            # Retain the official dialogue-pair ingestion granularity.
            for offset in range(0, len(messages), 2):
                ids = set(IMAGE_PATTERN.findall("\n".join(m["content"] for m in messages[offset:offset + 2])))
                result = self.client.add(messages[offset:offset + 2], self.namespace,
                                         self.namespace + "_" + session["session_id"], batch_size=2)
                for item in result:
                    if isinstance(item, dict):
                        key = item.get("id") or item.get("memory_id")
                        if key:
                            self.sources.setdefault(key, set()).update(ids)
            write_json(self.state_dir / "source_image_bindings.json",
                       {k: sorted(v) for k, v in self.sources.items()})

    def retrieve(self, query):
        result = self.client.search(query=query, user_id=self.namespace, top_k=self.config["retrieval_limit"])
        memories = [item for cube in result["text_mem"] for item in cube["memories"]]
        preferences = [item for cube in result.get("pref_mem", []) for item in cube["memories"]]
        # Current API returns preference buckets, while the bundled benchmark
        # still looks for the older pref_string field. Serialize native values;
        # do not run a second preference extractor or a replacement retrieval.
        pref_context = [json.dumps({"memory": item.get("memory"),
            "preference": item.get("metadata", {}).get("preference"),
            "preference_type": item.get("metadata", {}).get("preference_type")}, ensure_ascii=False)
            for item in preferences]
        context = "\n".join([*(item["memory"] for item in memories), *pref_context,
                             result.get("pref_string", ""), result.get("pref_note", "")])
        ids = set()
        for item in memories + preferences:
            ids.update(self.sources.get(item.get("id") or item.get("memory_id"), set()))
        return {"context": context, "source_image_ids": sorted(ids), "native_result": result,
                "retrieval_query": query}

    def answer(self, question, retrieved):
        task, visual = task_messages(self.dataset, question, retrieved["context"],
                                    retrieved["source_image_ids"], self.config["max_history_images"])
        template = original_string(WORKSPACE / self.config["source_dir"] /
                                   "evaluation/scripts/locomo/prompts.py", "ANSWER_PROMPT_MEMOS")
        prompt = template.format(context=retrieved["context"], question=question["prompt"])
        contract = answer_contract(question["task"])
        raw = self.api.complete([{"role": "system", "content": prompt + "\n\n" + contract}, task],
            temperature=self.config["temperature"], response_format=answer_response_format(question["task"]))
        return raw, {**visual, "answer_output_contract": contract, "answer_response_format": "json_schema",
                     "answer_output_contract_version": ANSWER_CONTRACT_VERSION}

    def close(self):
        pass
