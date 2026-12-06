"""Public dataset, frozen visual inputs and audited OpenAI-compatible transport.

No memory extraction, indexing or retrieval algorithm is implemented here.
"""
import ast
import base64
import hashlib
import importlib.util
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

from .model_policy import CHAT_MODEL, resolve_model, model_matches

WORKSPACE = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CAPTION_PROMPT = (
    "Describe only the visible image in English. Include subjects, colors and saturation, "
    "lighting, composition, clutter or simplicity, shapes, textures and photographic style. "
    "Include readable text and the positions of distinctive objects. Use at most 140 words. "
    "Do not infer a user's preferences, rate beauty, or refer to conversations or test answers."
)
CAPTION_PROMPT_HASH = hashlib.sha256(CAPTION_PROMPT.encode()).hexdigest()
IMAGE_PATTERN = re.compile(r"\bimg_[0-9a-f]{24}\b")
ANSWER_CONTRACT_VERSION = "typed_no_answer_example_v2"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_definitions(path, names, namespace):
    """Execute selected original definitions without the script's dataset/API side effects."""
    tree = ast.parse(Path(path).read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError(f"Original source definitions changed: {path}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def original_string(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing original prompt: {name}")


class PublicDataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.loader = load_module(self.root / "src/load_and_score.py", "aesmme_public_loader")
        reader = self.loader.read_jsonl

        def public_reader(path):
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(self.root / "public"):
                raise PermissionError("Inference may read only public/ records")
            return reader(resolved)

        self.loader.read_jsonl = public_reader
        self.data = self.loader.load_public(self.root, verify_hashes=True)

    def image_path(self, image_id):
        path = (self.root / self.data["images"][image_id]["path"]).resolve()
        if not path.is_relative_to(self.root / "media"):
            raise PermissionError("Image must be inside media/")
        return path

    def sessions(self, uid, cutoff):
        return [s for s in self.data["histories"][uid] if s["session_seq"] <= cutoff]

    def support_images(self, uid, cutoff):
        return {c["image_id"] for s in self.sessions(uid, cutoff) for m in s["messages"]
                for c in m["content"] if c["type"] == "image"}


class VisualCache:
    def __init__(self, root, dataset, expected_model=CHAT_MODEL, allow_variant=False):
        self.root = Path(root)
        self.dataset = dataset
        self.expected_model = expected_model
        self.allow_variant = allow_variant

    def path(self, iid):
        return self.root / (self.dataset.data["images"][iid]["sha256"] + ".json")

    def get(self, iid):
        row = json.loads(self.path(iid).read_text())
        if row["image_sha256"] != self.dataset.data["images"][iid]["sha256"]:
            raise ValueError("Frozen caption image hash mismatch")
        if not isinstance(row.get("caption"), str) or not row["caption"].strip():
            raise ValueError("Empty frozen visual description")
        if row.get("source_kind") != "image_only_caption":
            raise ValueError("Caption must declare image-only provenance")
        variant = row.get("model") != self.expected_model or row.get("prompt_sha256") != CAPTION_PROMPT_HASH
        if variant and not self.allow_variant:
            raise ValueError("Visual cache differs from default; use --allow-visual-variant to label reuse")
        return row

    def inspect(self, ids):
        available, missing, invalid, variants = {}, [], [], []
        for iid in sorted(ids):
            if not self.path(iid).exists():
                missing.append(iid)
                continue
            try:
                row = self.get(iid)
                available[iid] = digest(row)
                if row.get("model") != self.expected_model or row.get("prompt_sha256") != CAPTION_PROMPT_HASH:
                    variants.append(iid)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                invalid.append(iid)
        return {"available": len(available), "missing": missing, "invalid": invalid,
                "variant_count": len(variants), "fingerprint": digest(available)}

    def message_text(self, message):
        parts = []
        for part in message["content"]:
            if part["type"] == "text":
                parts.append(part["text"])
            else:
                iid = part["image_id"]
                parts.append(f"[Image {iid}: {self.get(iid)['caption']}]")
        return "\n".join(parts)

    def session_messages(self, session):
        prefix = f"[Session {session['session_seq']}, synthetic dialogue order; observed timestamp unavailable.]\n"
        messages, gallery = [], []
        for message in session["messages"]:
            ids = [c["image_id"] for c in message["content"] if c["type"] == "image"]
            text = self.message_text(message)
            if not ids and gallery and message["role"] == "user":
                # Input serialization only: resolve "first/second/this one" against
                # the images actually shown earlier. Feedback words stay unchanged.
                references = [f"{i + 1}={iid}: {self.get(iid)['caption']}" for i, iid in enumerate(gallery)]
                text += "\n[Earlier displayed images in this session, in order: " + " | ".join(references) + "]"
            if ids:
                gallery = ids
            messages.append({"role": message["role"], "content": prefix + text})
        return messages


def question_text(question):
    parts = [question["prompt"], "Options:"]
    for option in question["options"]:
        text = option.get("text", f"[Image {option.get('image_id', '')}]")
        parts.append(f"{option['option_id']}. {text}")
    parts.append(prediction_instructions(question["task"]))
    return "\n".join(parts)


def parse_prediction(raw, task):
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    candidates = [text]
    for marker in ["<final_answer>", "<answer>"]:
        if marker in text:
            candidates.insert(0, text.split(marker)[-1].split("</")[0].strip())
    for value in candidates:
        try:
            obj = json.loads(value)
            prediction = obj["prediction"] if isinstance(obj, dict) else obj
        except (ValueError, KeyError):
            prediction = value.upper().strip("() .")
        if task != "ranking":
            if isinstance(prediction, str) and prediction in {"A", "B", "C", "D"}:
                return prediction
        elif isinstance(prediction, list):
            groups = [[g] if isinstance(g, str) else g for g in prediction]
            if (all(isinstance(g, list) and g and all(isinstance(x, str) for x in g) for g in groups)
                    and sorted(x for g in groups for x in g) == list("ABCD")):
                return groups
    raise ValueError("Invalid or ambiguous model prediction")


def prediction_instructions(task):
    """Describe output types without supplying a candidate answer to imitate."""
    details = (
        "The prediction value must be an array of nonempty arrays of option letters. "
        "Order the groups from most to least preferred; letters in the same group are tied. "
        "Include every option letter exactly once."
        if task == "ranking" else
        "The prediction value must be a string containing exactly one of the available option letters."
    )
    return 'Return only one JSON object with the single key "prediction". ' + details


def answer_contract(task):
    return ("Benchmark output contract (replaces any prose or ANSWER: output instruction): "
            "Reason internally using the native memory instructions and supplied evidence. "
            + prediction_instructions(task)
            + " Do not output reasoning, prefixes, or markdown fences.")


def answer_response_format(task):
    letters = {"type": "string", "enum": list("ABCD")}
    prediction = ({"type": "array", "items": {"type": "array", "items": letters}}
                  if task == "ranking" else letters)
    return {"type": "json_schema", "json_schema": {"name": "benchmark_prediction", "strict": True,
        "schema": {"type": "object", "properties": {"prediction": prediction},
                   "required": ["prediction"], "additionalProperties": False}}}


def task_messages(dataset, question, context, additional_ids=(), max_history_images=8):
    """Attach only retrieved history images plus current candidates, never unselected history."""
    allowed = dataset.support_images(question["user_id"], question["history_cutoff_session_seq"])
    recovered = set(IMAGE_PATTERN.findall(context)) | set(additional_ids)
    unknown = recovered - allowed
    # Unknown/hallucinated IDs are not dereferenced, even if present in another user's history.
    recovered = sorted(recovered & allowed)
    if len(recovered) > max_history_images:
        raise ValueError("Retrieved visual evidence exceeds budget; explicitly increase max_history_images")
    content = [{"type": "text", "text": (
        "Benchmark task: infer this user's preferences from their own feedback, and ordinary facts from memory. "
        "Session numbers indicate synthetic order, not observed dates. Assistant suggestions are not user preferences.\n"
        + question_text(question))}]
    for iid in recovered:
        content.extend(image_parts(dataset, iid, f"Retrieved history image {iid}"))
    candidates = []
    for option in question["options"]:
        if "image_id" in option:
            candidates.append(option["image_id"])
            content.extend(image_parts(dataset, option["image_id"], f"Candidate option {option['option_id']}"))
    return {"role": "user", "content": content}, {"retrieved_image_ids": recovered,
        "candidate_image_ids": candidates, "ignored_non_support_ids": sorted(unknown)}


def image_parts(dataset, iid, label):
    path = dataset.image_path(iid)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode()
    return [{"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}]


def as_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: as_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_namespace(v) for v in value]
    return value


class APIRequestError(RuntimeError):
    def __init__(self, message, retryable=False):
        super().__init__(message)
        self.retryable = retryable


class AuditedAPI:
    """Small transport shim; original LLM/embedding providers retain their prompts and algorithms."""
    def __init__(self, output, model=CHAT_MODEL, base_url=None, key=None):
        resolve_model(model)
        self.output = Path(output)
        self.model = CHAT_MODEL if model is None else model
        self.base_url = (base_url or os.getenv("AESMME_API_BASE") or os.getenv("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.key = key or os.getenv("AESMME_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not self.key:
            raise ValueError("Set AESMME_API_KEY or OPENAI_API_KEY in the environment")
        self.stage = "initializing"
        self.failed_calls = 0
        self.lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_create))
        self.embeddings = SimpleNamespace(create=self.embedding_create)

    def record(self, row):
        self.output.mkdir(parents=True, exist_ok=True)
        with self.lock, (self.output / "api_calls.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def request(self, kind, payload):
        if kind == "chat/completions":
            payload = {**payload, "model": payload.get("model", self.model)}
        started = time.monotonic()
        row = {"stage": self.stage, "kind": kind, "requested_model": payload.get("model"),
               "input_sha256": digest(payload)}
        final_answer = kind == "chat/completions" and self.stage.endswith(":answer")
        timeout = 600 if final_answer else 180
        row.update(timeout_seconds=timeout, purpose="final_answer" if final_answer else "native")
        try:
            headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"}
            if final_answer:
                headers["x-aesmme-purpose"] = "final_answer"
            request = urllib.request.Request(self.base_url + "/" + kind,
                data=json.dumps(payload).encode(),
                headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.load(response)
            returned = body.get("model")
            row.update(returned_model=returned, usage=body.get("usage"), status="ok")
            identity_ok = (model_matches(payload["model"], returned) if kind == "chat/completions"
                           else returned == payload["model"])
            if not identity_ok:
                raise ValueError("Provider did not confirm the requested model identity")
            return body
        except Exception as error:
            self.failed_calls += 1
            row.update(status="failed", error_type=type(error).__name__)
            retryable = isinstance(error, (TimeoutError, OSError, urllib.error.URLError))
            if isinstance(error, urllib.error.HTTPError):
                row["http_status"] = error.code
                retryable = error.code in {408, 429, 500, 502, 503, 504}
                # The loopback gateway distinguishes transient failures from wrong
                # model identity. Never log provider bodies or credentials.
                try:
                    detail = json.loads(error.read(16384)).get("detail", {})
                    if isinstance(detail, dict) and isinstance(detail.get("retryable"), bool):
                        retryable = detail["retryable"]
                        row["gateway_error_type"] = detail.get("error_type")
                except (ValueError, AttributeError):
                    pass
            row["retryable"] = retryable
            raise APIRequestError(f"API {kind} failed ({type(error).__name__}); see redacted audit", retryable) from None
        finally:
            row["elapsed_seconds"] = time.monotonic() - started
            self.record(row)

    def chat_create(self, **payload):
        payload.setdefault("model", self.model)
        body = self.request("chat/completions", payload)
        for choice in body.get("choices", []):
            choice["message"].setdefault("tool_calls", None)
        return as_namespace(body)

    def embedding_create(self, **payload):
        return as_namespace(self.request("embeddings", payload))

    def complete(self, messages, temperature=0, max_tokens=2000, response_format=None):
        extra = {"response_format": response_format} if response_format is not None else {}
        response = self.chat_create(model=self.model, messages=messages,
                                    temperature=temperature, max_tokens=max_tokens, **extra)
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty model response")
        return text

    def chat_completion(self, model, messages, temperature=0.7, max_tokens=2000, response_format=None):
        if model != self.model:
            raise ValueError("Original MemoryOS requested a different model")
        return self.complete(messages, temperature, max_tokens, response_format=response_format)
