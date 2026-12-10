"""Run an existing memory backend against public Persona-AesMME forum snapshots."""
import argparse
import base64
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from functools import lru_cache
import hashlib
from io import BytesIO
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import urlparse


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS))
from aesmme_aesthetic_memory import grounded_tool, mam
from aesmme_aesthetic_memory.mam import digest, render_posts, write_json
from aesmme_aesthetic_memory.run import (
    ANSWER_PROTOCOL, FOUR_IMAGE_PROTOCOL, MAM_TOOL, complete_forum_answer, is_four_image, load_public,
    observe_four_images, wants_preferences,
)

NATIVE_BACKENDS = {
    'personavlm': 'personavlm',
    'm3agent': 'native',
    'amem': 'native',
    'memos': 'storage',
    'memoryos': 'storage',
    'mem0': 'storage',
}
BACKENDS = {'model_only': None, 'mam': 'aesmme_aesthetic_memory.mam', **NATIVE_BACKENDS}
SOURCE_TOOL_VERSIONS = {grounded_tool.SOURCE_VERSION, grounded_tool.CONTRAST_VERSION,
                        grounded_tool.BATCHED_VERSION, grounded_tool.QUOTE_RANK_VERSION}


class ModelOnly:
    def build(self, history, user):
        return None

    def retrieve(self, state, prompt):
        return []


def public_inventory(rows):
    histories = {}
    missing = set()

    def check(parts):
        for part in parts:
            if part['type'] == 'image' and not Path(part['path']).is_file():
                missing.add(part['path'])
            if part['type'] in {'quote', 'format'}:
                check(part['content'])

    formats = {}
    for row in rows:
        q = row['question']
        key = row['user_id'], q['history_id']
        if key not in histories:
            histories[key] = row['history']
            for p in row['history']['posts']:
                check(p['content'])
        for im in q['images'] + [o['image'] for o in q['options'] if 'image' in o]:
            if not Path(im['path']).is_file():
                missing.add(im['path'])
        kind = 'image_options' if 'image' in q['options'][0] else f"{len(q['options'])}_text_options"
        formats[kind] = formats.get(kind, 0) + 1
    return {'users': len({row['user_id'] for row in rows}), 'questions': len(rows),
            'snapshots': len(histories), 'formats': formats, 'missing_images': sorted(missing)}


class VisualFrontend:
    def __init__(self, api, output, max_side, caption_model=None, caption_cache=None):
        self.api, self.max_side = api, max_side
        self.caption_cache = caption_cache or output / 'captions'
        self.caption_model = caption_model or api.model

    @lru_cache(maxsize=64)
    def encode(self, path):
        from PIL import Image, ImageOps

        with Image.open(path) as source:
            source.draft('RGB', (self.max_side, self.max_side))
            im = ImageOps.exif_transpose(source)
            im.thumbnail((self.max_side, self.max_side))
            if 'A' in im.getbands() or 'transparency' in im.info:
                rgba = im.convert('RGBA')
                im = Image.new('RGB', rgba.size, 'white')
                im.paste(rgba, mask=rgba.getchannel('A'))
            else:
                im = im.convert('RGB')
            buf = BytesIO()
            im.save(buf, format='JPEG', quality=90)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')

    def describe(self, path):
        image_url = self.encode(Path(path))
        instruction = ('Describe only visible elements in this forum image for visual-memory retrieval. '
                       'Mention subject, arrangement, light, colour, and visible style where clear. '
                       'Use at most 60 words. Do not infer a user preference, identity, text outside the image, '
                       'or prior conversation.')
        key = digest([self.caption_model, self.api.base_url, instruction, image_url])
        self.caption_cache.mkdir(parents=True, exist_ok=True)
        path = self.caption_cache / (key + '.json')
        with (self.caption_cache / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                return json.loads(path.read_text())['caption']
            response = self.api.chat_create(model=self.caption_model, temperature=0, max_tokens=224, messages=[
                {'role': 'user', 'content': [{'type': 'text', 'text': instruction},
                                           {'type': 'image_url', 'image_url': {'url': image_url}}]},
            ])
            text = response.choices[0].message.content
            if not isinstance(text, str) or not text.strip():
                raise ValueError('The visual description is empty')
            write_json(path, {'model': self.caption_model, 'caption': text.strip()})
            return text.strip()


def render_evidence(posts, retrieved, visual, max_history_images=8, max_history_chars=12000):
    by_id = {post['id']: post for post in posts}
    refs, items, seen, allowed_images = {}, [], set(), set()

    def attach(parts, pid, ordinal):
        for part in parts:
            if part['type'] == 'image':
                ordinal[0] += 1
                refs[f'{pid}/image{ordinal[0]}'] = {'path': part['path']}
            if part['type'] in {'quote', 'format'}:
                attach(part['content'], pid, ordinal)

    def collect_images(parts):
        for part in parts:
            if part['type'] == 'image':
                allowed_images.add(part['path'])
            elif part['type'] in {'quote', 'format'}:
                collect_images(part['content'])

    for post in posts:
        collect_images(post['content'])

    image_count = 0
    omitted_images = 0

    def history_image(path):
        nonlocal image_count, omitted_images
        if image_count >= max_history_images:
            omitted_images += 1
            return None
        image_count += 1
        return visual.encode(path)

    for item in retrieved:
        if 'id' in item and 'content' in item:
            pid = item['id']
            if pid not in by_id or item != by_id[pid]:
                raise ValueError('Retrieved post differs from the allowed snapshot')
            if pid in seen:
                continue
            seen.add(pid)
            attach(item['content'], pid, [0])
            items.extend(render_posts({'posts': [item]}, refs, history_image))
        elif isinstance(item.get('text'), str) and item['text'].strip():
            items.append({'type': 'text', 'text': 'Retrieved memory: ' + item['text']})
            for path in dict.fromkeys(item.get('images', [])):
                if path not in allowed_images:
                    raise ValueError('Retrieved image is outside the allowed snapshot')
                url = history_image(Path(path))
                if url:
                    items.append({'type': 'image_url', 'image_url': {'url': url}})
        else:
            raise ValueError('A backend returned an invalid evidence block')
    kept = []
    remaining = max_history_chars
    omitted_text = False
    for item in items:
        if item['type'] == 'text':
            value = item['text']
            omitted_text |= len(value) > remaining
            if remaining <= 0:
                continue
            item = {'type': 'text', 'text': value[:remaining]}
            remaining -= len(item['text'])
        kept.append(item)
    if omitted_images or omitted_text:
        kept.append({'type': 'text', 'text': '[Some retrieved content exceeds the answer context budget.]'})
    return kept, sorted(seen)


def answer(api, visual, row, retrieved, *, mam_evidence=None, observations=None, preference_tool=None, tool_decided=False):
    q = row['question']
    question_images = len(q['images']) + sum('image' in option for option in q['options'])
    evidence, source_ids = render_evidence(row['history']['posts'], retrieved, visual,
                                           max_history_images=min(8, max(0, 24 - question_images)),
                                           max_history_chars=12000 if question_images <= 12 else 6000)
    if mam_evidence is not None:
        for item in mam_evidence:
            if set(item) != {'text'} or not isinstance(item['text'], str) or not item['text'].strip():
                raise ValueError('MAM must supply text-only preference summaries')
            evidence.append({'type': 'text', 'text': 'Modular aesthetic memory:\n' + item['text']})
    labels = [o['label'] for o in q['options']]
    trace = {'name': MAM_TOOL['name'], 'called': False}
    def lookup():
        preferences = preference_tool()
        trace.update(called=True, response_sha256=digest(preferences))
        return preferences

    raw = complete_forum_answer(api, row['target_name'], q, evidence, visual.encode, observations=observations,
                                preference_tool=lookup if preference_tool is not None else None, tool_decided=tool_decided)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or parsed.keys() != {'prediction'} or parsed['prediction'] not in labels:
        raise ValueError(f"Invalid answer format for {q['id']}")
    result = {'prediction': parsed['prediction'], 'raw': raw, 'retrieved_post_ids': source_ids,
              'retrieval_sha256': digest(retrieved)}
    if mam_evidence is not None:
        result['mam_evidence_sha256'] = digest(mam_evidence)
    if preference_tool is not None:
        result['mam_tool'] = trace
    return result


def ranked_quote_evidence(response):
    return [{'text': response['interpretation']}] + [{'text': row['quote']} for row in response['targets']['work']]


def run_backend(rows, backend, api, visual, output, media_root, *, mam_backend=None, inspect_four_images=False,
                use_mam_tool=False, tool_version="0.9", source_cache=None):
    revised = use_mam_tool and tool_version != "0.8"
    scoped = revised and tool_version == grounded_tool.SCOPED_VERSION
    source_first = revised and tool_version in SOURCE_TOOL_VERSIONS
    contrast = tool_version == grounded_tool.CONTRAST_VERSION
    batched = tool_version == grounded_tool.BATCHED_VERSION
    quote_rank = tool_version == grounded_tool.QUOTE_RANK_VERSION
    audit_candidates = batched or quote_rank
    if use_mam_tool and mam_backend is None:
        raise ValueError('MAM tool mode requires a memory backend')
    groups = {}
    for row in rows:
        key = row['user_id'], row['history']['id']
        groups.setdefault(key, []).append(row)
    predictions = {}
    model_only = isinstance(backend, ModelOnly)
    inspect_four_images = inspect_four_images or mam_backend is not None
    expected_arms = {'baseline', 'with_mam'} if mam_backend is not None else {'baseline'}
    for (uid, hid), group in groups.items():
        pending = []
        for row in group:
            q = row['question']
            path = output / 'answers' / (digest(q['id']) + '.json')
            if not path.exists():
                pending.append(row)
                continue
            result = json.loads(path.read_text())
            needs_observations = inspect_four_images and is_four_image(q)
            observations = result.get('four_image_observations', {})
            augmented = result['arms'].get('with_mam', {})
            tool_trace = augmented.get('mam_tool', {})
            valid_mam = (tool_trace.get('name') == MAM_TOOL['name']
                         and type(tool_trace.get('called')) is bool
                         and tool_trace['called'] == bool(tool_trace.get('response_sha256'))
                         if use_mam_tool else bool(augmented.get('mam_evidence_sha256')))
            if use_mam_tool:
                valid_mam = valid_mam and tool_trace.get('version', '0.8') == tool_version
                if revised:
                    called = tool_trace.get('called')
                    payload = tool_trace.get('response')
                    if called:
                        targets = {o['label'] for o in q['options']} if is_four_image(q) and not quote_rank else {'work'}
                        valid_mam = (valid_mam and isinstance(payload, dict) and
                                     set(payload.get('targets', {})) == targets and
                                     digest(payload) == tool_trace.get('response_sha256'))
                    if source_first:
                        valid_mam = valid_mam and called
                        if valid_mam and called and any(payload['targets'].values()):
                            evidence = (ranked_quote_evidence(payload) if quote_rank and grounded_tool.is_prediction(q)
                                        else payload)
                            valid_mam = tool_trace.get('answer_evidence_sha256') == digest(evidence)
                    if audit_candidates and grounded_tool.is_prediction(q):
                        audit_path = output / 'mam_candidate_audit' / path.name
                        audit = json.loads(audit_path.read_text()) if audit_path.is_file() else None
                        valid_mam = (valid_mam and isinstance(audit, dict)
                                     and audit.get('question_id') == q['id']
                                     and audit.get('user_id') == uid and audit.get('history_id') == hid
                                     and tool_trace.get('candidate_audit_sha256') == digest(audit))
                    if not called or (valid_mam and not any(payload['targets'].values())):
                        valid_mam = valid_mam and augmented.get('raw') == result['arms']['baseline']['raw'] and (
                            augmented.get('prediction') == result['arms']['baseline']['prediction'])
            if ((result['user_id'], result['question_id'], result['history_id']) != (uid, q['id'], hid)
                    or set(result['arms']) != expected_arms
                    or set(observations) != ({o['label'] for o in q['options']} if needs_observations else set())
                    or any(arm['prediction'] not in [o['label'] for o in q['options']]
                           for arm in result['arms'].values())
                    or (mam_backend is not None and
                        (result['arms']['baseline']['retrieval_sha256'] != result['arms']['with_mam']['retrieval_sha256']
                         or not valid_mam))):
                raise ValueError(f"Invalid checkpoint for {q['id']}")
            predictions[q['id']] = result
        if not pending:
            continue
        first = group[0]
        history = first['history']['posts']
        user = {'user_id': uid, 'target_name': first['target_name'], 'history_id': hid,
                'media_root': media_root}
        start_failures = api.failed_calls
        api.stage = f'{uid}:{hid}:ingestion'
        state = backend.build([] if model_only else deepcopy(history), user)
        try:
            mam_state = None
            if mam_backend is not None and not use_mam_tool:
                api.stage = f'{uid}:{hid}:mam_ingestion'
                mam_state = mam_backend.build(deepcopy(history), user)

            def get_preferences(question, observations, audit=None):
                nonlocal mam_state
                stage = api.stage
                try:
                    if source_first:
                        api.stage = question['id'] + ':mam_source_lookup'
                        retrieval = (api, first['history'], first['target_name'], question, observations, visual.encode)
                        recall = not grounded_tool.is_prediction(question)

                        def fetch():
                            if contrast and not recall:
                                return grounded_tool.contrast_preferences(*retrieval)
                            if quote_rank and not recall:
                                return grounded_tool.source_preferences(*retrieval, quote_rank=True, audit=audit)
                            if batched and not recall:
                                return grounded_tool.source_preferences(*retrieval, batched=True, audit=audit)
                            return grounded_tool.source_preferences(*retrieval, recall=recall)

                        if source_cache is None:
                            return fetch()
                        images = question['images']
                        if contrast or audit_candidates:
                            images = images + [option['image'] for option in question['options'] if 'image' in option]
                        cache_key = [grounded_tool.CODE_HASH, api.model, api.base_url, visual.max_side,
                                     uid, first['target_name'], first['history'], question, observations, recall,
                                     [hashlib.sha256(Path(im['path']).read_bytes()).hexdigest() for im in images]]
                        if contrast or audit_candidates:
                            cache_key.append(tool_version)
                        identity = digest(cache_key)
                        source_cache.mkdir(parents=True, exist_ok=True)
                        cached = source_cache / (identity + '.json')
                        with cached.with_suffix('.lock').open('a') as lock:
                            fcntl.flock(lock, fcntl.LOCK_EX)
                            if cached.is_file():
                                value = json.loads(cached.read_text())
                                if value['identity'] != identity or digest(value['result']) != value['sha256']:
                                    raise ValueError('Invalid cached MAM source evidence')
                                if audit is not None:
                                    cached_audit = value.get('audit')
                                    if not isinstance(cached_audit, dict) or digest(cached_audit) != value.get('audit_sha256'):
                                        raise ValueError('Invalid cached MAM candidate audit')
                                    audit.update(cached_audit)
                                return value['result']
                            result = fetch()
                            value = {'identity': identity, 'sha256': digest(result), 'result': result}
                            if audit is not None:
                                value.update(audit=audit, audit_sha256=digest(audit))
                            write_json(cached, value)
                            return result
                    if mam_state is None:
                        api.stage = f'{uid}:{hid}:mam_ingestion'
                        mam_state = mam_backend.build(deepcopy(history), user)
                    if revised:
                        api.stage = question['id'] + ':mam_match'
                        if scoped:
                            return grounded_tool.matching_preferences(api, mam_state.claims, question, observations,
                                                                      visual.encode, scoped=True)
                        return grounded_tool.matching_preferences(api, mam_state.claims, question, observations,
                                                                  visual.encode)
                    return mam_state.answer_preferences()
                finally:
                    api.stage = stage

            for row in pending:
                q = row['question']
                api.stage = f"{q['id']}:retrieval"
                retrieved = list(backend.retrieve(state, q['prompt']))
                observations = observe_four_images(api, q, visual.encode) if inspect_four_images else None
                api.stage = f"{q['id']}:answer"
                record = {'user_id': uid, 'question_id': q['id'], 'history_id': hid,
                          'arms': {'baseline': answer(api, visual, row, retrieved, observations=observations)}}
                if observations is not None:
                    record['four_image_observations'] = observations
                if revised:
                    trace = {'name': MAM_TOOL['name'], 'version': tool_version, 'called': False,
                             'route': 'event_recall'}
                    augmented = dict(record['arms']['baseline'])
                    if source_first or grounded_tool.is_prediction(q):
                        api.stage = q['id'] + ':mam_route'
                        call = source_first or wants_preferences(
                            api, "Predict this user's response to unseen work. " + q['prompt'])
                        trace.update(called=call, route='call' if call else 'agent_skip')
                        if call:
                            audit = {} if audit_candidates and grounded_tool.is_prediction(q) else None
                            response = get_preferences(q, observations, audit)
                            trace.update(response=response, response_sha256=digest(response))
                            if any(response['targets'].values()):
                                api.stage = q['id'] + ':with_mam:answer'
                                if quote_rank and grounded_tool.is_prediction(q):
                                    augmented = answer(api, visual, row, retrieved, observations=observations,
                                                       mam_evidence=ranked_quote_evidence(response))
                                    trace['answer_evidence_sha256'] = augmented['mam_evidence_sha256']
                                else:
                                    augmented = answer(api, visual, row, retrieved, observations=observations,
                                                       preference_tool=lambda: response, tool_decided=True)
                                    if source_first:
                                        trace['answer_evidence_sha256'] = augmented['mam_tool']['response_sha256']
                            if audit is not None:
                                audit_record = {'question_id': q['id'], 'user_id': uid, 'history_id': hid,
                                                'targets': audit}
                                trace['candidate_audit_sha256'] = digest(audit_record)
                                write_json(output / 'mam_candidate_audit' / (digest(q['id']) + '.json'), audit_record)
                    augmented['mam_tool'] = trace
                    record['arms']['with_mam'] = augmented
                elif mam_backend is not None:
                    api.stage = f"{q['id']}:with_mam:answer"
                    mam_evidence = None if use_mam_tool else list(mam_backend.retrieve(mam_state, q['prompt']))
                    record['arms']['with_mam'] = answer(api, visual, row, retrieved, mam_evidence=mam_evidence,
                                                        observations=observations,
                                                        preference_tool=(lambda: get_preferences(q, observations)) if use_mam_tool else None)
                if api.failed_calls != start_failures:
                    raise RuntimeError('A backend swallowed a model failure')
                write_json(output / 'answers' / (digest(q['id']) + '.json'), record)
                predictions[q['id']] = record
        finally:
            if hasattr(backend, 'release'):
                backend.release(state)
    result = [predictions[row['question']['id']] for row in rows]
    write_json(output / 'predictions.json', result)
    return result


def execute(args, rows, report):
    endpoint = urlparse(args.base_url)
    if (endpoint.scheme != 'http' or endpoint.hostname not in {'127.0.0.1', 'localhost', '::1'}
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or not args.model):
        raise ValueError('Supply an explicit local model and a loopback-only HTTP endpoint')
    deployment = args.home / 'baselines' / 'Persona-AesMME-memory3'
    if args.architecture in {'memos', 'memoryos', 'mem0'} and 'memory3_root' in args.backend_options:
        deployment = Path(args.backend_options['memory3_root']).expanduser().resolve()
    runtime = deployment / 'experiments' / 'aesmme_memory3'
    sys.path.insert(0, str(runtime if runtime.is_dir() else EXPERIMENTS / 'aesmme_memory3'))
    from aesmme_memory.common import AuditedAPI

    grounded = args.with_mam_tool and args.mam_tool_version != '0.8'
    scoped = grounded and args.mam_tool_version == grounded_tool.SCOPED_VERSION
    source_first = grounded and args.mam_tool_version in SOURCE_TOOL_VERSIONS

    class CompleteAPI(AuditedAPI):
        def chat_create(self, **payload):
            result = super().chat_create(**payload)
            schema_name = (payload.get('response_format') or {}).get('json_schema', {}).get('name')
            contrast_retry = args.mam_tool_version == grounded_tool.CONTRAST_VERSION and schema_name in {
                'mam_prediction_query', 'mam_prediction_source', 'mam_prediction_verify', 'mam_prediction_fit',
            }
            batched_retry = args.mam_tool_version == grounded_tool.BATCHED_VERSION and schema_name in {
                'mam_batch_source', 'mam_batch_visual',
            }
            quote_retry = args.mam_tool_version == grounded_tool.QUOTE_RANK_VERSION and schema_name == 'mam_quote_rank'
            scoped_retry = (
                scoped and schema_name in {'mam_evidence', 'mam_scoped_check', 'mam_match'}
                or source_first and schema_name in {'mam_source_query', 'mam_source_select',
                                                     'mam_recall_query', 'mam_recall_select'}
                or contrast_retry or batched_retry or quote_retry
            )
            if ((schema_name == 'mam_preferences' or scoped_retry) and len(result.choices) == 1
                    and getattr(result.choices[0], 'finish_reason', None) == 'length'):
                self.record({'stage': self.stage, 'status': 'mam_structured_length_retry' if scoped_retry
                             else 'mam_summary_length_retry',
                             'finish_reason': 'length', 'repetition_penalty': 1.12})
                messages = deepcopy(payload['messages'])
                messages[0]['content'] += '\nOutput compact JSON on one line.'
                if not (contrast_retry or batched_retry or quote_retry):
                    messages[0]['content'] += ' Avoid quoting titles or text inside the paragraph.'
                messages[0]['content'] += ' Close all fields and the outer object promptly.'
                retry = {**payload, 'messages': messages, 'repetition_penalty': 1.12}
                if scoped_retry:
                    retry['max_tokens'] = payload['max_tokens'] + 1500
                result = super().chat_create(**retry)
            if len(result.choices) != 1 or getattr(result.choices[0], 'finish_reason', None) != 'stop':
                self.failed_calls += 1
                raise ValueError('Incomplete model response')
            return result

    args.api = CompleteAPI(args.output, model=args.model, base_url=args.base_url, key='local-only')
    visual = VisualFrontend(args.api, args.output, args.max_image_side, args.caption_model, args.caption_cache)
    args.describe_image = visual.describe
    args.encode_image = visual.encode
    module = BACKENDS[args.architecture]
    implementation = (mam if args.architecture == 'mam'
                      else importlib.import_module('forum_baselines.' + module) if module else None)
    protocol = {**report, 'mode': 'execute', 'status': 'running', 'model': args.model,
                'caption_model': visual.caption_model, 'max_image_side': args.max_image_side,
                'base_url': args.base_url, 'inputs_sha256': digest(rows),
                'backend_options_sha256': digest(args.backend_options),
                'caption_cache': str(args.caption_cache) if args.caption_cache else None,
                'runner_sha256': digest(Path(__file__).read_text()),
                'answer_builder_sha256': digest(Path(complete_forum_answer.__code__.co_filename).read_text()),
                'adapter_sha256': digest(Path(implementation.__file__).read_text()) if implementation else None}
    if args.with_mam or args.with_mam_tool:
        protocol['mam'] = {'version': 'mam-tool-' + args.mam_tool_version if grounded else mam.VERSION,
                           'adapter_sha256': digest(Path(mam.__file__).read_text()),
                           'cache': str(args.mam_cache) if args.mam_cache else None}
    if grounded:
        protocol['mam']['tool_sha256'] = grounded_tool.CODE_HASH
    extraction_archive = None
    if args.mam_extraction_archive:
        archive = args.mam_extraction_archive.resolve()
        sources = archive / 'experiments/aesmme_aesthetic_memory'
        extraction_archive = {'root': str(archive),
                              'writer_sha256': hashlib.sha256((sources / 'mam.py').read_bytes()).hexdigest(),
                              'tool_sha256': hashlib.sha256((sources / 'grounded_tool.py').read_bytes()).hexdigest()}
        protocol['mam']['extraction_archive'] = extraction_archive
    protocol.pop('model_calls', None)
    previous = args.output / 'protocol.json'
    if previous.exists():
        old = json.loads(previous.read_text())
        if not args.resume or any(old.get(key) != value for key, value in protocol.items() if key != 'status'):
            raise ValueError('Run already exists with a different or non-resumable protocol')
        if old['status'] == 'complete':
            raise ValueError('Run is already complete')
    write_json(args.output / 'protocol.json', protocol)
    try:
        backend = implementation.open_backend(args) if implementation else ModelOnly()
        try:
            mam_backend = (mam.open_backend(SimpleNamespace(api=args.api, output=args.mam_cache or args.output / 'mam',
                                                           backend_options={'grounded_tool': grounded,
                                                                            'scoped_tool': scoped,
                                                                            'extraction_archive': extraction_archive}))
                           if args.with_mam or args.with_mam_tool else None)
            records = run_backend(rows, backend, args.api, visual, args.output, args.dataset / 'model_inputs_en',
                                  mam_backend=mam_backend, inspect_four_images=args.architecture == 'mam',
                                  use_mam_tool=args.with_mam_tool, tool_version=args.mam_tool_version,
                                  source_cache=(args.mam_cache / 'source' if source_first and args.mam_cache else None))
        finally:
            if hasattr(backend, 'close'):
                backend.close()
        protocol.update(status='complete', completed_questions=len(records))
    except Exception as error:
        protocol.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        write_json(args.output / 'protocol.json', protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', choices=sorted(BACKENDS), required=True)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--home', type=Path, default=Path.home() / 'Persona-AesMME')
    parser.add_argument('--backend-options', type=Path, help='Architecture-specific JSON options')
    parser.add_argument('--users', nargs='+')
    parser.add_argument('--questions', nargs='+', help='Optional exact public question IDs for a smoke test')
    parser.add_argument('--model', help='Model ID served by the local multimodal endpoint')
    parser.add_argument('--caption-model', help='Optional local visual encoder model ID')
    parser.add_argument('--caption-cache', type=Path, help='Share identical image-only captions between baselines')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--max-image-side', type=int, default=1024)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true')
    mam_options = parser.add_mutually_exclusive_group()
    mam_options.add_argument('--with-mam', action='store_true', help='Pair native answers with an injected MAM summary')
    mam_options.add_argument('--with-mam-tool', action='store_true', help='Pair native answers with a versioned MAM tool')
    parser.add_argument('--mam-tool-version',
                        choices=['0.8', '0.9', grounded_tool.SCOPED_VERSION, grounded_tool.SOURCE_VERSION,
                                 grounded_tool.CONTRAST_VERSION, grounded_tool.BATCHED_VERSION,
                                 grounded_tool.QUOTE_RANK_VERSION],
                        help='Optional tool protocol, default 0.9')
    parser.add_argument('--mam-cache', type=Path, help='Reuse the same MAM snapshot and classification cache across paired runs')
    parser.add_argument('--mam-extraction-archive', type=Path, help='Read matching v0.9 extraction checkpoints for v0.10')
    args = parser.parse_args()
    if args.mam_tool_version and not args.with_mam_tool:
        parser.error('--mam-tool-version requires --with-mam-tool')
    args.mam_tool_version = args.mam_tool_version or '0.9'
    if args.mam_extraction_archive and not (args.with_mam_tool and args.mam_tool_version == grounded_tool.SCOPED_VERSION):
        parser.error('--mam-extraction-archive requires the scoped MAM tool')
    args.dataset = args.dataset.resolve()
    args.home = args.home.expanduser().resolve()
    args.output = args.output.resolve()
    paired = args.with_mam or args.with_mam_tool
    if paired and args.architecture not in NATIVE_BACKENDS:
        parser.error(f'MAM add-on modes support: {", ".join(NATIVE_BACKENDS)}')
    if args.mam_cache:
        if not paired:
            parser.error('--mam-cache requires --with-mam or --with-mam-tool')
        args.mam_cache = args.mam_cache.resolve()
    if args.max_image_side < 1:
        parser.error('--max-image-side must be positive')
    args.image_root = args.dataset / 'media'
    args.backend_options = json.loads(args.backend_options.read_text()) if args.backend_options else {}
    if not isinstance(args.backend_options, dict):
        parser.error('--backend-options must contain a JSON object')
    rows = load_public(args.dataset, args.users)
    if args.questions:
        requested = set(args.questions)
        rows = [row for row in rows if row['question']['id'] in requested]
        if {row['question']['id'] for row in rows} != requested:
            parser.error('Unknown public question ID')
    report = {**public_inventory(rows), 'architecture': args.architecture, 'mode': 'preflight',
              'gold_read': False, 'model_calls': 0, 'answer_protocol': ANSWER_PROTOCOL}
    if paired:
        report['arms'] = ['baseline', 'with_mam']
    if args.with_mam_tool:
        tool_protocol = {'0.8': 'optional-json-call-v1', '0.9': 'source-scoped-v2',
                         grounded_tool.SCOPED_VERSION: 'source-scoped-v3',
                         grounded_tool.SOURCE_VERSION: 'source-passage-retrieval-v2',
                         grounded_tool.CONTRAST_VERSION: 'source-polarity-visual-fit-v1',
                         grounded_tool.BATCHED_VERSION: 'batched-candidate-selection-v1',
                         grounded_tool.QUOTE_RANK_VERSION: 'shared-ranked-quotes-v1'}
        report['mam_tool'] = {'name': MAM_TOOL['name'], 'protocol': tool_protocol[args.mam_tool_version],
                             'version': args.mam_tool_version}
    if paired or args.architecture == 'mam':
        report['four_image_protocol'] = FOUR_IMAGE_PROTOCOL
    if report['missing_images']:
        raise FileNotFoundError(report['missing_images'][:5])
    if not args.execute:
        write_json(args.output / 'preflight.json', report)
        print(json.dumps(report))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        paths = [args.output / '.lock']
        if args.mam_cache and args.mam_tool_version not in SOURCE_TOOL_VERSIONS:
            args.mam_cache.mkdir(parents=True, exist_ok=True)
            paths.append(args.mam_cache / '.paired_mam.lock')
        for path in paths:
            lock = locks.enter_context(path.open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, rows, report)


if __name__ == '__main__':
    main()
