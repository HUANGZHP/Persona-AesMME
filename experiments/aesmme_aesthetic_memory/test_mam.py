"""Offline boundary/integration regression tests, not model quality measurements."""
from copy import deepcopy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mam import AestheticMemory, ForumMemoryBackend, MemoryAddon, MODULES, digest, image_refs, own_spans
from run import FullContextAgent, load_public, run_pairs


def summary_fixture(messages):
    rows = [json.loads(line) for line in messages[-1]["content"].splitlines()]
    return json.dumps({
        side: [{"condition": row["condition"] or "in the source work", "treatment": row["scope"][:220],
                "evidence_numbers": [row["evidence_number"]]} for row in rows if row["polarity"] == side]
        for side in ("positive", "negative")
    })


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        for name in ["one.png", "two.png"]:
            (self.root / name).write_bytes(name.encode())
        self.target = "Emma Bennett"
        self.quote = "I like the muted colours, provided the subject remains clear."
        self.post = {"id": "P2", "author": self.target, "date": "2020-01-02T12:00:00+00:00", "content": [
            {"type": "quote", "content": [{"type": "text", "text": "I hate these colours."}]},
            {"type": "text", "text": self.quote}]}
        self.history = {"id": "H1", "posts": [{"id": "P1", "author": "Member", "date": "2020-01-01T12:00:00+00:00",
            "content": [{"type": "image", "path": str(self.root / "one.png")}]}, self.post]}
        self.mem = AestheticMemory("F1", self.target, self.history)

    def output(self, module="color_light", category="palette", polarity="positive", **changes):
        opinion = {"image_refs": ["P1/image1"], "module": module, "category": category,
                   "polarity": polarity, "quote": self.quote,
                   "confidence": 0.9, "explicit_link": True, "binding": "clear", "scope_kind": "whole",
                   "scope": "the colours", "condition": "provided the subject remains clear"}
        opinion.update(changes)
        return {"visual": [{"image_ref": "P1/image1", "module": "color_light", "category": "palette",
                            "confidence": 0.9, "description": "Muted saturation."}], "opinions": [opinion]}

    def consume(self, output):
        self.mem.consume(self.post, output, self.mem.refs)

    def test_small_fixed_schema(self):
        self.assertEqual(set(MODULES), {"color_light", "composition", "subject_expression", "style_technique"})
        self.assertTrue(all(2 <= len(c) <= 3 for c in MODULES.values()))

    def test_four_dimensions_reach_forum_memory_and_answer_context(self):
        features = [
            ("subject_expression", "subject_depiction", "I love the way the fox turns to look back.", "backward gaze"),
            ("composition", "visual_focus", "The two focal points compete for my attention.", "competing focal points"),
            ("color_light", "palette", "The orange is too vivid.", "vivid orange"),
            ("color_light", "lighting", "I like how light falls from the side.", "side lighting"),
            ("style_technique", "mark_making", "I like the broad brush marks.", "broad brush marks"),
            ("style_technique", "representation", "The simplified shapes work for me.", "simplified shapes"),
            ("subject_expression", "mood_narrative", "I love the tense atmosphere.", "tense atmosphere"),
        ]
        history = deepcopy(self.history)
        history["posts"].append({**self.post, "id": "P3", "date": "2020-01-03T12:00:00+00:00"})
        responses = []
        for post, examples in zip(history["posts"][1:], (features[:4], features[4:])):
            post["content"] = []
            output = {"visual": [], "opinions": []}
            for module, category, quote, scope in examples:
                post["content"].append({"type": "text", "text": quote})
                polarity = "negative" if category in {"visual_focus", "palette"} else "positive"
                row = self.output(module=module, category=category, polarity=polarity, quote=quote,
                                  condition="", scope=scope)
                output["visual"].append({**row["visual"][0], "module": module, "category": category,
                                         "description": scope})
                output["opinions"].append(row["opinions"][0])
            responses.append(json.dumps(output))
        api = Mock(model="local-fixture", base_url="http://localhost/v1")
        api.complete.side_effect = lambda messages, **kwargs: (
            summary_fixture(messages) if kwargs["response_format"]["json_schema"]["name"] == "mam_preferences"
            else responses.pop(0))
        backend = ForumMemoryBackend(SimpleNamespace(api=api, output=self.root / "four", backend_options={}))
        backend.visual.encode = lambda path: "data:image/png;base64," + path.stem
        memory = backend.build(history["posts"], {"user_id": "F1", "target_name": self.target, "history_id": "H1"})

        response_schema = api.complete.call_args_list[0].kwargs["response_format"]["json_schema"]["schema"]
        visual_fields = response_schema["properties"]["visual"]["items"]["properties"]
        self.assertEqual(set(visual_fields["module"]["enum"]), set(MODULES))
        self.assertEqual(set(visual_fields["category"]["enum"]), {cat for levels in MODULES.values() for cat in levels})
        modules = memory.module_state()
        self.assertEqual(modules["color_light"]["lighting"]["positive_image_sets"], 1)
        self.assertEqual(modules["color_light"]["palette"]["negative_image_sets"], 1)
        self.assertEqual(modules["composition"]["visual_focus"]["negative_image_sets"], 1)
        context = backend.retrieve(memory, "Would this user like the photo?")[0]["text"]
        paragraphs = dict(block.split(": ", 1) for block in context.split("\n\n"))
        self.assertEqual(set(paragraphs), set(MODULES))
        self.assertEqual(api.complete.call_count, 2 + len(MODULES))
        for module, _, quote, scope in features:
            self.assertIn(f"{scope} (in the source work)", paragraphs[module])
            self.assertNotIn(quote, context)
        self.assertEqual(context, backend.retrieve(memory, "Another question")[0]["text"])
        self.assertEqual({(row["module"], row["category"]) for row in memory.evidence},
                         {(module, category) for module, category, _, _ in features})

    def test_visual_evidence_must_match_the_specific_category(self):
        self.consume(self.output(category="tonal_values", scope="bright midtones"))
        self.assertEqual(self.mem.events[0]["reason"], "missing_or_unclear_matching_visual_evidence")
        self.assertFalse(self.mem.evidence)
        with self.assertRaisesRegex(ValueError, "module/category"):
            self.consume(self.output(category="visual_focus"))

    def test_dimension_opinion_requires_a_feature_scope(self):
        self.consume(self.output(scope=" "))
        self.assertEqual(self.mem.events[0]["reason"], "missing_feature_scope")
        self.assertFalse(self.mem.evidence)

    def test_condition_is_not_an_unconditional_vote(self):
        self.consume(self.output())
        state = self.mem.state()["modules"]["color_light"]["palette"]
        self.assertEqual(state["status"], "insufficient")
        self.assertEqual(len(state["conditional_evidence_ids"]), 1)
        self.assertEqual(self.mem.evidence[0]["quote"], self.quote)

    def test_generic_work_praise_does_not_fill_dimensions(self):
        self.consume(self.output(module="work", category=None))
        self.assertEqual(len(self.mem.work_evidence), 1)
        self.assertFalse(self.mem.evidence)
        self.assertTrue(all(v["status"] == "insufficient" for m in self.mem.state()["modules"].values() for v in m.values()))

    def test_no_explicit_dimension_link_defers(self):
        self.consume(self.output(explicit_link=False))
        self.assertEqual(self.mem.events[0]["decision"], "DEFER")
        self.assertFalse(self.mem.evidence)

    def test_conflicts_remain_mixed(self):
        self.consume(self.output(condition=""))
        other = deepcopy(self.post)
        other.update(id="P3", date="2020-01-03T12:00:00+00:00", content=[{"type": "text", "text": "I dislike the muted colours here."}])
        history = deepcopy(self.history)
        history["posts"].append(other)
        mem = AestheticMemory("F1", self.target, history)
        mem.consume(self.post, self.output(condition=""), mem.prefix_refs(1))
        mem.consume(other, self.output(polarity="negative", condition="", quote=other["content"][0]["text"]), mem.refs)
        s = mem.state()["modules"]["color_light"]["palette"]
        self.assertEqual((s["positive_image_sets"], s["negative_image_sets"], s["status"]), (1, 1, "mixed"))

    def test_repeated_work_not_counted_twice(self):
        out = self.output(condition="")
        out["opinions"].append({**out["opinions"][0], "scope": "same image, another observation"})
        self.consume(out)
        self.consume(out)
        self.assertEqual(len(self.mem.evidence), 2)
        self.assertEqual(self.mem.state()["modules"]["color_light"]["palette"]["positive_image_sets"], 1)

    def test_low_confidence_and_ambiguous_referent_defer(self):
        for changes in [{"confidence": 0.3}, {"binding": "ambiguous"}]:
            mem = AestheticMemory("F1", self.target, self.history)
            mem.consume(self.post, self.output(**changes), mem.refs)
            self.assertFalse(mem.evidence)
            self.assertEqual(mem.events[0]["decision"], "DEFER")

    def test_unknown_is_internal_ignore_not_test_label(self):
        self.consume(self.output(polarity="unknown"))
        self.assertEqual(self.mem.events[0]["decision"], "IGNORE")
        self.assertFalse(self.mem.evidence)

    def test_quoted_third_party_is_rejected(self):
        self.assertNotIn("I hate these colours.", own_spans(self.post["content"]))
        with self.assertRaisesRegex(ValueError, "unquoted"):
            self.consume(self.output(quote="I hate these colours."))

    def test_other_author_cannot_update(self):
        with self.assertRaises(ValueError):
            self.mem.consume(self.history["posts"][0], self.output(), self.mem.refs)

    def test_fabricated_quote_rejected(self):
        with self.assertRaises(ValueError):
            self.consume(self.output(quote="I love abstraction."))

    def test_unknown_and_future_image_rejected(self):
        with self.assertRaises(ValueError):
            self.consume(self.output(image_refs=["P999/image1"]))
        later = {"id": "P3", "author": "Member", "date": "2020-01-03T12:00:00+00:00", "content": [
            {"type": "image", "path": str(self.root / "two.png")}]}
        h = deepcopy(self.history)
        h["posts"].append(later)
        mem = AestheticMemory("F1", self.target, h)
        with self.assertRaisesRegex(ValueError, "Future"):
            mem.consume(self.post, self.output(), mem.refs)

    def test_entire_output_is_atomic(self):
        out = self.output(condition="")
        out["opinions"].append({**out["opinions"][0], "quote": "invented"})
        with self.assertRaises(ValueError):
            self.consume(out)
        self.assertFalse(self.mem.events)

    def test_visual_classification_does_not_invent_opinion(self):
        out = self.output()
        out["opinions"] = []
        self.consume(out)
        self.assertFalse(self.mem.evidence)
        self.assertEqual(self.mem.events[0]["decision"], "IGNORE")

    def test_cache_binds_source_model_and_content(self):
        complete = Mock(return_value=json.dumps(self.output()))
        self.mem.build(complete, "local-model", self.root / "calls")
        other = AestheticMemory("F1", self.target, self.history)
        other.build(complete, "local-model", self.root / "calls")
        self.assertEqual(complete.call_count, 1)
        saved = next(p for p in (self.root / "calls").glob("*.json") if ".raw." not in p.name)
        row = json.loads(saved.read_text())
        row["output"]["opinions"][0]["polarity"] = "negative"
        saved.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            AestheticMemory("F1", self.target, self.history).build(complete, "local-model", self.root / "calls")

    def test_classifier_never_receives_later_posts_or_question(self):
        future = {"id": "P3", "author": self.target, "date": "2020-01-03T12:00:00+00:00",
                  "content": [{"type": "text", "text": "UNIQUE_FUTURE_MARKER"}]}
        h = deepcopy(self.history)
        h["posts"].append(future)
        complete = Mock(side_effect=[json.dumps(self.output()), json.dumps({"visual": [], "opinions": []})])
        AestheticMemory("F1", self.target, h).build(complete, "local-model", self.root / "calls")
        self.assertNotIn("UNIQUE_FUTURE_MARKER", json.dumps(complete.call_args_list[0].args))
        self.assertIn("UNIQUE_FUTURE_MARKER", json.dumps(complete.call_args_list[1].args))

    def test_forum_update_uses_accumulated_state_and_source_beyond_eight_posts(self):
        posts = deepcopy(self.history["posts"])
        source = "Mist covers the red boathouse near the harbour."
        posts[0]["content"].insert(0, {"type": "text", "text": source})
        earlier = "I like the muted colours here."
        posts[1]["content"][-1]["text"] = earlier
        for i in range(10):
            posts.append({"id": f"filler-{i}", "author": "Member", "date": "2020-01-03T12:00:00+00:00",
                          "content": [{"type": "text", "text": "Unrelated discussion."},
                                      {"type": "image", "path": str(self.root / "two.png")}]})
        later = "I dislike the muted colours here."
        posts.extend([
            {"id": "revisit", "author": self.target, "date": "2020-01-04T12:00:00+00:00",
             "content": [{"type": "quote", "content": [{"type": "text", "text": source}]},
                         {"type": "text", "text": later}]},
            {"id": "later-source", "author": "Member", "date": "2020-01-05T12:00:00+00:00",
             "content": [{"type": "text", "text": "FUTURE_MARKER"},
                         {"type": "image", "path": str(self.root / "two.png")}]},
        ])
        outcomes = [self.output(quote=earlier, condition=""),
                    self.output(quote=later, condition="", polarity="negative")]
        api = Mock(model="local-fixture", base_url="http://localhost/v1")
        api.complete.side_effect = lambda messages, **kwargs: (
            summary_fixture(messages) if kwargs["response_format"]["json_schema"]["name"] == "mam_preferences"
            else json.dumps(outcomes.pop(0)))
        backend = ForumMemoryBackend(SimpleNamespace(api=api, output=self.root / "standalone", backend_options={}))
        backend.visual.encode = lambda path: "data:image/png;base64," + path.stem
        user = {"user_id": "F1", "history_id": "H1", "target_name": self.target}
        memory = backend.build(posts, user)

        self.assertEqual(api.complete.call_count, 3)
        for i, call in enumerate(api.complete.call_args_list[:2]):
            content = call.args[0][-1]["content"]
            state_text = next(block["text"] for block in content
                              if block.get("text", "").startswith("Accumulated memory before this post: "))
            state = json.loads(state_text.split(": ", 1)[1])
            self.assertEqual(state["modules"]["color_light"]["palette"]["positive_image_sets"], i)
        self.assertIn({"type": "text", "text": "Image reference: P1/image1"}, content)
        self.assertIn({"type": "image_url", "image_url": {"url": "data:image/png;base64,one"}}, content)
        self.assertNotIn("FUTURE_MARKER", json.dumps(content))
        self.assertEqual(memory.state()["modules"]["color_light"]["palette"]["status"], "mixed")
        self.assertEqual([row["quote"] for row in memory.evidence], [earlier, later])
        self.assertEqual(backend.build(posts, user).evidence, memory.evidence)
        self.assertEqual(api.complete.call_count, 3)

    def test_explicit_text_preference_updates_without_an_image(self):
        quote = "I prefer abstract paintings."
        post = {**self.post, "content": [{"type": "text", "text": quote}]}
        output = self.output(module="style_technique", category="representation", image_refs=[], quote=quote,
                             scope="abstract paintings", condition="")
        output["visual"] = []
        api = Mock(model="local-fixture", base_url="http://localhost/v1")
        api.complete.side_effect = lambda messages, **kwargs: (
            summary_fixture(messages) if kwargs["response_format"]["json_schema"]["name"] == "mam_preferences"
            else json.dumps(output))
        backend = ForumMemoryBackend(SimpleNamespace(api=api, output=self.root / "verbal", backend_options={}))
        memory = backend.build([post], {"user_id": "F1", "history_id": "H1", "target_name": self.target})
        self.assertEqual(api.complete.call_count, 2)
        representation = memory.state()["modules"]["style_technique"]["representation"]
        self.assertEqual(representation["status"], "positive_evidence")
        self.assertEqual(representation["explicit_verbal_preference_posts"]["positive"], 1)
        self.assertEqual(representation["positive_image_sets"], 0)
        self.assertEqual(memory.evidence[0]["quote"], quote)
        output["opinions"][0].update(module="work", category=None)
        with self.assertRaisesRegex(ValueError, "image references"):
            memory.consume(post, output, {})

    def test_changed_pixels_change_memory_identity(self):
        before = self.mem.identity
        (self.root / "one.png").write_bytes(b"changed")
        self.assertNotEqual(before, AestheticMemory("F1", self.target, self.history).identity)

    def test_nonchronological_snapshot_rejected(self):
        h = deepcopy(self.history)
        h["posts"].reverse()
        with self.assertRaisesRegex(ValueError, "chronological"):
            AestheticMemory("F1", self.target, h)

    def test_original_date_formats_and_unavailable_image_marker(self):
        from mam import render_posts, validate_history
        h = deepcopy(self.history)
        h["posts"][0]["date"] = "01/01/2020 12:00:00"
        h["posts"][1]["date"] = "02/01/2020 12:00:00"
        h["posts"][1]["content"].append({"type": "unavailable_image", "text": "[Original image unavailable]"})
        validate_history(h)
        self.assertEqual(len(image_refs(h)), 1)
        rendered = render_posts(h, image_refs(h))
        self.assertTrue(any("no visible pixels" in p.get("text", "") for p in rendered))
        self.assertNotIn("[Original image unavailable]", own_spans(h["posts"][1]["content"]))
        h["posts"][0]["date"] = "2020-01-01T12:00:00+0800"
        h["posts"][1]["date"] = "2020-01-02T12:00:00+0800"
        validate_history(h)

    def test_addon_preserves_original_question_and_retrieval(self):
        q = {"id": "Q1", "history_id": "H1", "prompt": "Question", "options": [{"label": "A", "text": "Positive"}]}
        retrieval = {"context": "native evidence"}
        original = digest([q, retrieval])
        agent = Mock()
        agent.answer.return_value = ('{"prediction":"A"}', {})
        self.mem.summarize_preferences(Mock(), "local-fixture", self.root / "preferences.json")
        wrapper = MemoryAddon(agent, self.mem)
        self.assertEqual(wrapper.answer(q, retrieval)[0], '{"prediction":"A"}')
        self.assertEqual(original, digest([q, retrieval]))
        passed = agent.answer.call_args.args
        self.assertIn("Modular aesthetic memory", passed[0]["prompt"])
        self.assertEqual(passed[1], retrieval)
        with self.assertRaises(ValueError):
            wrapper.answer({**q, "history_id": "H2"}, retrieval)

    def test_preference_summary_keeps_conditions_and_audits_uncited_sources(self):
        self.consume(self.output())
        self.consume(self.output(scope="muted tones in the foreground", polarity="negative"))
        self.consume(self.output(scope="an earlier positive detail"))
        self.consume(self.output(module="work", category=None))
        path = self.root / "preferences.json"

        def conclude(messages, **kwargs):
            self.assertIn(self.quote, messages[-1]["content"])
            self.assertEqual(len(messages[-1]["content"].splitlines()), 3)
            result = json.loads(summary_fixture(messages))
            result["positive"] = [{"condition": "provided the subject remains clear", "treatment": "the muted palette",
                                   "evidence_numbers": [1]}]
            result["negative"][0]["condition"] = "on the foreground in the source work"
            return json.dumps(result)

        complete = Mock(side_effect=conclude)
        self.mem.summarize_preferences(complete, "local-fixture", path)
        self.mem.summarize_preferences(complete, "local-fixture", path)
        complete.assert_called_once()
        audit = json.loads(path.read_text())
        color = audit["preferences"]["color_light"]
        self.assertEqual(color["positive_evidence_ids"], [self.mem.evidence[0]["id"]])
        self.assertEqual(color["negative_evidence_ids"], [self.mem.evidence[1]["id"]])
        self.assertEqual(color["uncited_evidence_ids"], [self.mem.evidence[2]["id"]])
        preferences = self.mem.answer_preferences()
        self.assertEqual(preferences["composition"], "Insufficient evidence")
        self.assertIn("provided the subject remains clear", preferences["color_light"])
        self.assertIn("disliked muted tones in the foreground (on the foreground in the source work)",
                      preferences["color_light"])
        self.assertNotIn(self.quote, json.dumps(preferences))
        self.assertNotIn("evidence_ids", json.dumps(preferences))

    def test_summary_receives_all_evidence_and_rejects_missing_or_mismatched_negative_citations(self):
        for index in range(60):
            polarity = "negative" if index == 59 else "positive"
            self.consume(self.output(scope=f"Observation {index}: " + "detail " * 80, polarity=polarity))

        def reply(messages, **kwargs):
            prompt = messages[-1]["content"]
            self.assertGreater(len(prompt), 24000)
            self.assertEqual(len(prompt.splitlines()), len(self.mem.evidence))
            result = {
                "positive": [{"condition": "when the subject remains clear", "treatment": "the muted palette",
                              "evidence_numbers": list(range(1, 60))}],
                "negative": [{"condition": negative_condition, "treatment": "the dark foreground",
                              "evidence_numbers": negative_refs}],
            }
            return json.dumps(result)

        complete = Mock(side_effect=reply)
        path = self.root / "summary.json"
        negative_condition = "in the source work"
        for negative_refs in ([], [1], [61]):
            with self.subTest(negative_refs=negative_refs):
                with self.assertRaisesRegex(ValueError, "negative preference summary citations"):
                    self.mem.summarize_preferences(complete, "local-fixture", path)
                self.assertFalse(path.exists())
        negative_refs = [60]
        negative_condition = "  "
        with self.assertRaisesRegex(ValueError, "Invalid preference condition"):
            self.mem.summarize_preferences(complete, "local-fixture", path)
        self.assertFalse(path.exists())
        negative_condition = "in the source work"
        self.mem.summarize_preferences(complete, "local-fixture", path)
        audit = json.loads(path.read_text())
        self.assertEqual(audit["input_evidence_ids"], [event["id"] for event in self.mem.evidence])
        self.assertEqual(len(audit["preferences"]["color_light"]["positive_evidence_ids"]), 59)
        self.assertEqual(audit["preferences"]["color_light"]["uncited_evidence_ids"], [])


class RunnerTests(unittest.TestCase):
    """The fixture uses invented posts; never exported as dataset evidence."""
    setUp = MemoryTests.setUp
    output = MemoryTests.output
    def public_fixture(self):
        (self.root / "media").mkdir()
        (self.root / "media/one.png").write_bytes(b"pixels")
        (self.root / "model_inputs_en").mkdir()
        h = deepcopy(self.history)
        h["posts"][0]["content"][0]["path"] = "../media/one.png"
        q = {"id": "F1-Q1", "history_id": "H1", "answer_format": "two_option", "prompt": "Choose for Emma.", "images": [],
             "options": [{"label": "A", "text": "Positive"}, {"label": "B", "text": "Negative"}]}
        path = self.root / "model_inputs_en/F1.json"
        d = {"user_id": "F1", "target_name": self.target, "histories": [h], "questions": [q]}
        path.write_text(json.dumps(d))
        return path, d

    def test_public_loader_rejects_gold_and_preserves_quotes(self):
        path, d = self.public_fixture()
        rows = load_public(self.root)
        self.assertEqual(rows[0]["history"]["posts"][1]["content"], self.post["content"])
        d["questions"][0]["gold"] = "A"
        path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "gold"):
            load_public(self.root)

    def test_public_image_escape_rejected(self):
        path, d = self.public_fixture()
        d["histories"][0]["posts"][0]["content"][0]["path"] = "../audit/answer.png"
        path.write_text(json.dumps(d))
        with self.assertRaises(ValueError):
            load_public(self.root)

    def test_paired_end_to_end_with_frozen_retrieval_and_snapshot_isolation(self):
        self.public_fixture()
        rows = load_public(self.root)
        second = deepcopy(rows[0])
        second["question"].update(id="F1-Q2", history_id="H2")
        second["history"]["id"] = "H2"
        rows.append(second)
        api = Mock()
        api.complete.side_effect = lambda messages, **kwargs: (
            summary_fixture(messages) if kwargs["response_format"]["type"] == "json_schema"
            else json.dumps(self.output()))
        agents = []
        class Agent:
            def __init__(self, **kwargs):
                self.ingested, self.calls, self.closed = None, [], False
                agents.append(self)
            def ingest(self, history):
                self.ingested = deepcopy(history)
            def retrieve(self, prompt):
                self.query = prompt
                return {"native": self.ingested["id"], "query": prompt}
            def answer(self, q, retrieved):
                self.calls.append(deepcopy([q, retrieved]))
                retrieved["mutation_probe"] = True
                return '{"prediction":"B"}', {"agent_made_answer": True}
            def close(self):
                self.closed = True
        results = run_pairs(rows, api, "local-model", self.root / "run", Agent)
        self.assertEqual(len(results), 2)
        self.assertNotEqual(results[0]["arms"]["baseline"]["history_identity"], results[1]["arms"]["baseline"]["history_identity"])
        for row, agent in zip(results, agents):
            self.assertTrue(agent.closed)
            base, mam = row["arms"]["baseline"], row["arms"]["with_mam"]
            self.assertEqual(base["retrieval_sha256"], mam["retrieval_sha256"])
            self.assertEqual(base["prediction"], mam["prediction"])
            self.assertNotIn("Modular", agent.query)
            prompts = [c[0]["prompt"] for c in agent.calls]
            self.assertEqual(sum("Modular aesthetic memory" in p for p in prompts), 1)

    def test_full_context_agent_attaches_pixels_in_option_order(self):
        self.public_fixture()
        row = load_public(self.root)[0]
        api = Mock()
        api.complete.return_value = '{"prediction":"A"}'
        a = FullContextAgent(api)
        a.ingest(row["history"])
        q = row["question"]
        q["options"] = [{"label": "A", "image": {"path": str(self.root / "one.png")}}, {"label": "B", "text": "Other"}]
        a.answer(q, a.retrieve(q["prompt"]))
        blocks = api.complete.call_args.args[0][-1]["content"]
        self.assertEqual(sum(b["type"] == "image_url" for b in blocks), 1)
        self.assertLess(next(i for i,b in enumerate(blocks) if b.get("text") == "Option A: "),
                        next(i for i,b in enumerate(blocks) if b.get("text") == "Option B: Other"))

    def test_forum_answer_protocol_is_shared_with_and_without_memory(self):
        from forum_baselines.run import BACKENDS, ModelOnly, run_backend

        self.public_fixture()
        rows = load_public(self.root)
        fixture = rows[0]
        for name, labels, image_options in (("recall", "ABCD", False), ("binary", "AB", False),
                                            ("four_image", "ABCD", True)):
            row = deepcopy(fixture)
            image = {"path": str(self.root / "media/one.png")}
            row["question"].update(id=name, images=[] if image_options else [image],
                                   options=[{"label": label, **({"image": image} if image_options else
                                                                 {"text": f"Choice {label}"})} for label in labels])
            visual = Mock()
            visual.encode.return_value = "data:image/jpeg;base64,example"
            expected = None
            for architecture in BACKENDS:
                with self.subTest(task=name, architecture=architecture):
                    api = Mock(failed_calls=0)
                    api.complete.return_value = '{"prediction":"A"}'
                    backend = ModelOnly() if architecture == "model_only" else Mock()
                    if architecture != "model_only":
                        backend.retrieve.return_value = [{"text": f"Evidence from {architecture}"}]
                    run_backend([row], backend, api, visual, self.root / name / architecture, self.root / "media")
                    messages, = api.complete.call_args.args
                    common = (messages[0], messages[1]["content"][0], messages[2], api.complete.call_args.kwargs)
                    if expected is None:
                        expected = common
                    self.assertEqual(common, expected)
                    memory = messages[1]["content"][1]["text"]
                    self.assertEqual(memory, "[No memory evidence supplied.]" if architecture == "model_only"
                                     else f"Retrieved memory: Evidence from {architecture}")
                    count = sum(block["type"] == "image_url" for block in messages[2]["content"])
                    self.assertEqual(count, len(labels) if image_options else 1)

    def test_forum_native_pair_shares_retrieval_and_resumes_both_arms(self):
        from forum_baselines.run import run_backend

        self.public_fixture()
        rows = load_public(self.root)
        row = rows[0]
        image = row["history"]["posts"][0]["content"][0]
        native_memory = [{"text": "Original context. " * 800, "images": [image["path"]]}]
        native = Mock()
        native.retrieve.return_value = native_memory
        addon = Mock()
        preferences = [{"text": "color_light: Emma enjoys a muted palette when the subject stays clear."}]
        addon.retrieve.return_value = preferences
        visual = Mock()
        visual.encode.return_value = "data:image/jpeg;base64,example"
        api = Mock(failed_calls=0)
        api.complete.side_effect = ['{"prediction":"B"}', '{"prediction":"A"}']
        output = self.root / "forum_pair"
        media = self.root / "model_inputs_en"
        result = run_backend(rows, native, api, visual, output, media, mam_backend=addon)

        native.retrieve.assert_called_once_with(native.build.return_value, row["question"]["prompt"])
        native.release.assert_called_once_with(native.build.return_value)
        self.assertEqual(addon.build.call_args, native.build.call_args)
        self.assertEqual(addon.build.call_args.args[0], row["history"]["posts"])
        self.assertEqual(addon.build.call_args.args[1]["history_id"], row["question"]["history_id"])
        base_call, mam_call = api.complete.call_args_list
        self.assertEqual(base_call.kwargs, mam_call.kwargs)
        base_messages, = base_call.args
        mam_messages, = mam_call.args
        self.assertEqual(base_messages[0], mam_messages[0])
        self.assertEqual(base_messages[2], mam_messages[2])
        self.assertEqual(base_messages[1]["content"], mam_messages[1]["content"][:-1])
        self.assertIn("context budget", base_messages[1]["content"][-1]["text"])
        self.assertEqual(mam_messages[1]["content"][-1], {
            "type": "text", "text": "Modular aesthetic memory:\n" + preferences[0]["text"],
        })
        base, mam = (result[0]["arms"][key] for key in ("baseline", "with_mam"))
        self.assertEqual((base["prediction"], mam["prediction"]), ("B", "A"))
        self.assertEqual(base["retrieval_sha256"], digest(native_memory))
        self.assertEqual(base["retrieval_sha256"], mam["retrieval_sha256"])
        self.assertEqual(mam["mam_evidence_sha256"], digest(preferences))

        resumed = run_backend(rows, native, api, visual, output, media, mam_backend=addon)
        self.assertEqual(resumed, result)
        self.assertEqual(native.build.call_count, 1)
        self.assertEqual(addon.build.call_count, 1)
        self.assertEqual(api.complete.call_count, 2)

    def test_four_images_are_seen_individually_before_shared_comparison(self):
        from forum_baselines.run import run_backend

        self.public_fixture()
        rows = load_public(self.root)
        question = rows[0]["question"]
        question["prompt"] = "Which image would Emma dislike?"
        question["options"] = [{"label": label, "image": {"path": str(self.root / f"{label}.png")}}
                               for label in "ABCD"]
        native = Mock()
        native.retrieve.return_value = [{"text": "Native memory"}]
        addon = Mock()
        addon.retrieve.return_value = [{"text": "The user dislikes clouds when they obscure the subject."}]
        visual = Mock()
        visual.encode.side_effect = lambda path: "data:image/png;base64," + path.stem
        notes = {module: f"observation for {module}" for module in MODULES}
        api = Mock(failed_calls=0)
        api.complete.side_effect = [json.dumps(notes)] * 4 + ['{"prediction":"D"}'] * 2
        output = self.root / "four_image_pair"
        result = run_backend(rows, native, api, visual, output, self.root, mam_backend=addon)

        calls = api.complete.call_args_list
        self.assertEqual(len(calls), 6)
        for call, label in zip(calls[:4], "ABCD"):
            messages, = call.args
            self.assertEqual(len(messages), 1)
            parts = messages[0]["content"]
            self.assertEqual([part["image_url"]["url"] for part in parts if part["type"] == "image_url"],
                             ["data:image/png;base64," + label])
            self.assertNotIn(question["prompt"], json.dumps(messages))
            self.assertNotIn("Native memory", json.dumps(messages))
        base, augmented = [call.args[0] for call in calls[4:]]
        self.assertEqual(base[0], augmented[0])
        self.assertEqual(base[-1], augmented[-1])
        self.assertEqual(sum("Visual observations:" in part.get("text", "") for part in base[-1]["content"]), 4)
        self.assertEqual(base[1]["content"], augmented[1]["content"][:-1])
        self.assertEqual(result[0]["four_image_observations"], dict.fromkeys("ABCD", notes))
        self.assertEqual(run_backend(rows, native, api, visual, output, self.root, mam_backend=addon), result)
        self.assertEqual(api.complete.call_count, 6)

    def test_optional_mam_tool_uses_only_current_snapshot_and_can_be_skipped(self):
        from forum_baselines.run import run_backend

        self.public_fixture()
        rows = load_public(self.root)
        second = deepcopy(rows[0])
        second["history"]["id"] = "H2"
        second["question"].update(id="Q2", history_id="H2")
        rows.append(second)
        native, addon = Mock(), Mock()
        native.retrieve.return_value = [{"text": "Native memory"}]
        memories = {module: "Insufficient evidence" for module in MODULES}
        memories["color_light"] = "The user liked muted tones (when the subject remains clear)."
        addon.build.return_value.answer_preferences.return_value = memories
        api = Mock(failed_calls=0)
        api.complete.side_effect = [
            '{"prediction":"A"}', '{"action":"skip"}', '{"prediction":"B"}',
            '{"prediction":"A"}', '{"action":"call"}',
            '{"prediction":"B"}',
        ]
        output = self.root / "mam_tool_pair"
        result = run_backend(rows, native, api, Mock(), output, self.root, mam_backend=addon, use_mam_tool=True, tool_version="0.8")

        addon.build.assert_called_once()
        self.assertEqual(addon.build.call_args.args[1]["history_id"], "H2")
        addon.build.return_value.answer_preferences.assert_called_once_with()
        self.assertEqual(native.retrieve.call_count, 2)
        for row, called in zip(result, (False, True)):
            base, augmented = (row["arms"][arm] for arm in ("baseline", "with_mam"))
            self.assertEqual(base["retrieval_sha256"], augmented["retrieval_sha256"])
            self.assertEqual(augmented["mam_tool"]["called"], called)
        self.assertEqual(result[1]["arms"]["with_mam"]["mam_tool"]["response_sha256"], digest(memories))
        self.assertEqual(api.complete.call_args_list[0], api.complete.call_args_list[2])
        before, decision, final = [c.args[0] for c in api.complete.call_args_list[-3:]]
        self.assertEqual(decision[1]["content"], second["question"]["prompt"])
        self.assertEqual(final[:3], before)
        self.assertNotIn(memories["color_light"], json.dumps(decision))
        self.assertIn(memories["color_light"], final[-1]["content"])
        self.assertEqual(run_backend(rows, native, api, Mock(), output, self.root,
                                     mam_backend=addon, use_mam_tool=True, tool_version="0.8"), result)
        self.assertEqual(api.complete.call_count, 6)

    def test_grounded_writer_resolves_own_passages_and_checks_scoped_claims(self):
        from aesmme_aesthetic_memory import grounded_tool
        user = {"user_id": "F1", "history_id": "H1", "target_name": self.target}
        own = "I dislike glare on the printed letters, unless the sign is backlit."
        post = {**self.post, "content": [
            {"type": "quote", "content": [{"type": "text", "text": "I love shiny signs."}]},
            {"type": "format", "content": [{"type": "text", "text": "My notes:\n" + own}]}]}
        passage = grounded_tool.passages(post["content"])
        index = next(i for i, entry in passage.items() if entry[3] == own)
        self.assertNotIn("shiny", repr(passage))
        candidate = self.output(image_refs=[], polarity="negative", module="color_light", category="lighting",
                                scope="glare on printed lettering", condition="except for backlit signs")["opinions"][0]
        candidate.pop("quote")
        candidate.update(source_id=index, basis="stated_preference")
        bad = {**candidate, "source_id": "absent"}
        api = Mock(model="fixture", base_url="local")
        api.complete.side_effect = [json.dumps({"visual": [], "opinions": [bad, candidate]}),
                                    json.dumps({"1": {"supported": True, "scope": "glare on printed lettering",
                                                      "condition": "except for backlit signs",
                                                      "basis":"stated_preference"}})]
        backend = ForumMemoryBackend(SimpleNamespace(api=api, output=self.root / "grounded",
                                                    backend_options={"grounded_tool": True}))
        mem = backend.build([post], user)
        self.assertEqual(len(mem.claims), 1)
        self.assertEqual(mem.claims[0]["condition"], "except for backlit signs")
        self.assertEqual(mem.claims[0]["polarity"], "negative")
        self.assertEqual(mem.evidence[0]["quote"], own)
        self.assertEqual(mem.evidence[0]["source_location"], list(passage[index][:3]))
        self.assertEqual(mem.events[0]["decision"], "DEFER")
        self.assertEqual(backend.build([post], user).claims, mem.claims)
        self.assertEqual(api.complete.call_count, 2)

    def test_grounded_matching_selects_from_visible_target_and_keeps_empty_options(self):
        from aesmme_aesthetic_memory import grounded_tool
        claims = [dict(id=str(i), module="style_technique", polarity="positive", basis="specific_example",
                       scope_kind="region", scope="broken edges", condition="in a distant silhouette")
                  for i in range(1, 27)]
        q = {"prompt": "Which would she display?", "options": [{"label": c, "image": {"path": c}} for c in "ABCD"],
             "images": []}
        notes = {c: {m: c+" note" for m in MODULES} for c in "ABCD"}
        api = Mock()
        def grade_call(messages, **settings):
            data = json.loads(messages[-1]["content"][0]["text"])
            return json.dumps({i: {"feature": "visible", "condition": (
                "met" if data["current_work"]["color_light"] == "A note" and i in {"24","25"} else "unknown")}
                for i in data["historical_features"]})
        api.complete.side_effect = grade_call
        result = grounded_tool.matching_preferences(api, claims, q, notes, Mock())
        self.assertEqual([c["id"] for c in result["targets"]["A"]], ["25"])
        self.assertFalse(any(result["targets"][c] for c in "BCD"))
        self.assertNotIn("D note", json.dumps(api.complete.call_args_list[0].args))
        self.assertIn("D note", json.dumps(api.complete.call_args_list[-1].args))
        api.complete.side_effect = ['{"work":{"2":"direct"}}']
        q.update(images=[{"path":"poster.png"}], options=[{"label":"A","text":"Positive"},{"label":"B","text":"Negative"}])
        encode = Mock(return_value="data:image/png;base64,fixture")
        with self.assertRaisesRegex(ValueError, "Invalid MAM evidence selection"):
            grounded_tool.matching_preferences(api, claims[:1], q, None, encode)
        encode.assert_called_once_with(Path("poster.png"))

    def test_scoped_writer_recovers_explicit_aspects_without_accepting_unbound_example(self):
        from aesmme_aesthetic_memory import grounded_tool
        own = "I usually avoid distracting backgrounds, unless the setting tells the story."
        post = {**self.post, "content": [
            {"type": "quote", "content": [{"type": "text", "text": "Busy backgrounds look good to me."}]},
            {"type": "text", "text": own},
        ]}
        candidate = self.output(image_refs=[], polarity="negative", explicit_link=False, scope="the image")["opinions"][0]
        candidate.pop("quote")
        candidate.update(source_id="1", basis="specific_example")
        judgment = {"aspect": "background", "polarity": "negative", "scope": "distracting backgrounds",
                    "condition": "unless the setting tells the story", "basis": "stated_preference"}
        api = Mock(model="fixture", base_url="local")
        api.complete.side_effect = [
            json.dumps({"visual": [], "opinions": [candidate]}),
            json.dumps({"0": [judgment, {**judgment, "basis": "specific_example"},
                             {**judgment, "scope": "the image"}]}),
        ]
        user = {"user_id": "F1", "history_id": "H1", "target_name": self.target}
        backend = ForumMemoryBackend(SimpleNamespace(api=api, output=self.root / "scoped", backend_options={
            "grounded_tool": True, "scoped_tool": True}))
        mem = backend.build([post], user)
        self.assertEqual(mem.events[0]["reason"], "no_explicit_dimension_opinion")
        self.assertEqual(mem.claims, [{**judgment, "module": "composition", "scope_kind": "whole",
                                       "id": "1", "post_id": post["id"], "event_id": mem.events[0]["id"]}])
        review = json.loads(api.complete.call_args_list[1].args[0][1]["content"])
        self.assertEqual(review["0"]["source"], own)
        self.assertNotIn("look good to me", str(review))

    def test_scoped_tool_returns_only_relevant_treatment_with_satisfied_conditions(self):
        from aesmme_aesthetic_memory import grounded_tool
        q = {"prompt": "How would Emma feel about the background?", "images": [],
             "options": [{"label": "A", "text": "Positive"}, {"label": "B", "text": "Negative"}]}
        bg = {"aspect": "background", "scope": "distracting background texture", "polarity": "negative",
              "scope_kind": "region", "condition": "when it draws attention from the subject",
              "module": "composition", "basis": "stated_preference"}
        claims = [{**bg, "id": "1"}, {**bg, "id": "2", "aspect": "lighting", "scope": "bright overhead sun"},
                  {**bg, "id": "3", "scope": "blurry backdrop"}, {**bg, "id": "4", "scope": "bright backdrop"}]
        api = Mock()
        api.complete.side_effect = [
            '{"aspects":["background"]}',
            json.dumps({"1": {"feature": "visible", "condition": "met", "relevance": "direct"},
                        "3": {"feature": "visible", "condition": "met", "relevance": "unrelated"},
                        "4": {"feature": "visible", "condition": "unknown", "relevance": "direct"}}),
        ]
        selected = grounded_tool.matching_preferences(api, claims, q, None, Mock(), scoped=True)
        self.assertEqual(selected["asked_aspects"], ["background"])
        self.assertEqual([entry["id"] for entry in selected["targets"]["work"]], ["1"])
        self.assertNotIn("bright overhead sun", str(api.complete.call_args.args))

    def test_scoped_writer_replays_an_identical_v09_extraction_snapshot(self):
        from aesmme_aesthetic_memory import grounded_tool
        archive = {"root": str(self.root / "archive"), "writer_sha256": "writer-hash", "tool_sha256": "tool-hash"}
        api = Mock(model="fixture", base_url="local")
        version = self.mem.state()["version"]
        identity = digest([version, archive["writer_sha256"], "F1", self.target, self.history,
                           self.mem.refs, self.mem.threshold])
        identity = digest([identity, archive["tool_sha256"], api.model, api.base_url])
        cached = Path(archive["root"]) / "mam_cache/part/snapshots" / identity[:24]
        cached.mkdir(parents=True)
        state = {**self.mem.state(), "identity": identity, "version": grounded_tool.VERSION}
        (cached / "memory.json").write_text(json.dumps(state))
        (cached / "audit_events.json").write_text("[]")
        (cached / "verified_preferences.json").write_text("{}")
        backend = ForumMemoryBackend(SimpleNamespace(api=api, output=self.root / "scoped", backend_options={
            "grounded_tool": True, "scoped_tool": True, "extraction_archive": archive}))
        memory = backend.build(self.history["posts"], {"user_id": "F1", "target_name": self.target,
                                                       "history_id": self.history["id"]})
        self.assertEqual(memory.classifier["replayed_extraction"], str(cached))
        api.complete.assert_not_called()

    def test_scoped_tool_drops_evidence_shared_by_all_four_options(self):
        from aesmme_aesthetic_memory import grounded_tool
        q = {"prompt": "Which print would Emma like?", "images": [],
             "options": [{"label": letter, "image": {}} for letter in "ABCD"]}
        common = {"aspect": "palette", "scope": "muted tones", "polarity": "positive",
                  "scope_kind": "whole", "condition": "", "module": "color_light", "basis": "stated_preference"}
        claims = [{**common, "id": "1"}, {**common, "id": "2", "scope": "harsh neon patches", "polarity": "negative"}]
        api = Mock()
        applies = {"feature": "visible", "condition": "unrestricted", "relevance": "direct"}
        absent = {**applies, "feature": "absent"}
        api.complete.side_effect = ['{"aspects":[]}'] + [
            json.dumps({"1": applies, "2": applies if label == "C" else absent}) for label in "ABCD"]
        selected = grounded_tool.matching_preferences(api, claims, q, dict.fromkeys("ABCD", {}), Mock(), scoped=True)
        self.assertEqual({t: [x["id"] for x in v] for t, v in selected["targets"].items()},
                         {"A": [], "B": [], "C": ["2"], "D": []})

    def test_grounded_pair_reuses_baseline_on_recall_skip_or_no_matching_evidence(self):
        from forum_baselines.run import run_backend
        self.public_fixture()
        fixture = load_public(self.root)[0]
        rows = []
        for i in range(4):
            r = deepcopy(fixture)
            r["question"]["id"] = str(i)
            texts = ["A", "B", "C", "D"] if i == 0 else ["Positive", "Negative"]
            r["question"]["options"] = [{"label": label, "text": t} for label, t in zip("ABCD", texts)]
            rows.append(r)
        native, addon, api = Mock(), Mock(), Mock(failed_calls=0)
        native.retrieve.return_value = []
        addon.build.return_value.claims = []
        api.complete.side_effect = ['{"prediction":"B"}', '{"prediction":"B"}', '{"action":"skip"}',
                                    '{"prediction":"A"}', '{"action":"call"}',
                                    '{"prediction":"A"}', '{"action":"call"}', '{"prediction":"B"}']
        empty = {"targets":{"work":[]}}
        match = {"targets":{"work":[{"id":"1","scope":"narrow stripes","polarity":"positive"}]}}
        out = self.root / "grounded_pair"
        with patch("forum_baselines.run.grounded_tool.matching_preferences", side_effect=[empty,match]) as find:
            result = run_backend(rows, native, api, Mock(), out, self.root, mam_backend=addon, use_mam_tool=True)
        self.assertEqual(find.call_count, 2)
        addon.build.assert_called_once()
        for k, route in enumerate(("event_recall","agent_skip","call","call")):
            arms = result[k]["arms"]
            self.assertEqual(arms["with_mam"]["mam_tool"]["route"], route)
            self.assertEqual(arms["with_mam"]["retrieval_sha256"], arms["baseline"]["retrieval_sha256"])
            if k < 3:
                self.assertEqual(arms["baseline"]["raw"], arms["with_mam"]["raw"])
        self.assertEqual(api.complete.call_count, 8)
        self.assertEqual(run_backend(rows, native, api, Mock(), out, self.root, mam_backend=addon,
                                     use_mam_tool=True), result)
        record = next(out.glob("answers/" + digest("3") + ".json"))
        corrupted = json.loads(record.read_text())
        corrupted["arms"]["with_mam"]["mam_tool"]["response"]["targets"]["work"] = []
        record.write_text(json.dumps(corrupted))
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
            run_backend(rows, native, api, Mock(), out, self.root, mam_backend=addon, use_mam_tool=True)

    def test_source_ranking_can_recover_an_old_opinion_and_excludes_quotes(self):
        from aesmme_aesthetic_memory import grounded_tool

        own = "I prefer a quiet background behind birds, unless the surroundings add to the story."
        other = "I love a distracting background full of bright branches."
        history = {
            "id": "H1",
            "posts": [
                {**self.post, "content": [
                    {"type": "quote", "content": [{"type": "text", "text": other}]},
                    {"type": "format", "content": [{"type": "text", "text": own}]},
                ]},
                {**self.post, "id": "other-speaker", "author": "Another member",
                 "content": [{"type": "text", "text": other}]},
                *[{**self.post, "id": f"recent-{i}",
                   "content": [{"type": "text", "text": f"I liked that lens on a walk at dawn {i}."}]}
                  for i in range(35)],
            ],
        }
        candidates = grounded_tool.rank_source_passages(history, self.target, ["background", "bird"], limit=3)
        self.assertLessEqual(len(candidates), 3)
        self.assertIn((self.post["id"], own), {(p["post_id"], p["quote"]) for p in candidates.values()})
        self.assertNotIn(other, json.dumps(candidates))

    def test_source_tool_compares_four_separate_observations_and_checks_evidence_ids(self):
        from aesmme_aesthetic_memory import grounded_tool

        q = {"prompt": "Which work would the user like?", "images": [],
             "options": [{"label": label, "image": {"path": label}} for label in "ABCD"]}
        notes = {label: {"palette": f"private-observation-{label}"} for label in "ABCD"}
        api, encode = Mock(), Mock()
        seen = []

        def respond(messages, **settings):
            schema = settings["response_format"]["json_schema"]["name"]
            request = json.loads(messages[-1]["content"][0]["text"])
            label = request["current_work"]["palette"][-1]
            self.assertEqual(sum(note["palette"] in json.dumps(request) for note in notes.values()), 1)
            seen.append((schema, label))
            if schema == "mam_source_query":
                return json.dumps({"focus": "colour saturation", "terms": ["muted colours"]})
            self.assertEqual(schema, "mam_source_select")
            if label != "C":
                return '{"matches":[]}'
            source = "absent-in-this-snapshot" if forge_id else next(iter(request["passages"]))
            return json.dumps({"matches": [{
                "id": source, "aspect": "palette", "polarity": "positive", "scope": "muted colours",
                "condition": "provided the subject remains clear", "match": "comparable",
                "basis": "stated_preference",
            }]})

        api.complete.side_effect = respond
        forge_id = False
        result = grounded_tool.source_preferences(api, self.history, self.target, q, notes, encode)
        expected = [(stage, label) for label in "ABCD" for stage in ("mam_source_query", "mam_source_select")]
        self.assertEqual(seen, expected)
        self.assertEqual({target for target, matches in result["targets"].items() if matches}, {"C"})
        self.assertEqual(result["targets"]["C"][0]["quote"], self.quote)
        encode.assert_not_called()
        forge_id = True
        with self.assertRaisesRegex(ValueError, "Invalid source evidence match"):
            grounded_tool.source_preferences(api, self.history, self.target, q, notes, encode)

    def test_v012_checks_own_words_before_comparing_each_actual_option(self):
        from aesmme_aesthetic_memory import grounded_tool

        q = {"prompt": "Which work would the user like?", "images": [],
             "options": [{"label": label, "image": {"path": label}} for label in "ABCD"]}
        broken_claim = {"quote": self.quote, "feature": "harsh saturation", "polarity": "negative",
                        "scope": "general", "condition": "provided the subject remains clear"}
        api = Mock()
        pictures = []
        current_image = None

        def respond(messages, **settings):
            nonlocal current_image
            schema = settings["response_format"]["json_schema"]["name"]
            blocks = messages[-1]["content"]
            request = json.loads(blocks[0]["text"])
            if schema == "mam_prediction_query":
                self.assertEqual(len(blocks), 2)
                current_image = blocks[1]["image_url"]["url"]
                pictures.append(current_image)
                return json.dumps({"focus": "saturation", "terms": ["muted colours"],
                                   "cues": [f"Observed treatment in {current_image}"]})
            if schema == "mam_prediction_source":
                self.assertEqual(len(blocks), 1)
                self.assertNotIn("options", request)
                self.assertNotIn("I hate these colours.", json.dumps(request))
                source = next(iter(request["passages"]))
                return json.dumps({"claims": [
                    {"id": source, **broken_claim},
                    {"id": source, **broken_claim, "feature": "muted colours", "quote": "An invented quote."},
                    {"id": source, **broken_claim, "feature": "muted colours"},
                ]})
            if schema == "mam_prediction_verify":
                self.assertEqual(len(blocks), 1)
                self.assertEqual(list(request), ["1"])
                self.assertNotIn("polarity", request["1"])
                return '{"decisions":[{"id":"1","polarity":"negative"}]}'
            self.assertEqual(schema, "mam_prediction_fit")
            self.assertEqual(blocks[1]["image_url"]["url"], current_image)
            self.assertEqual(list(request["judgments"]), ["1"])
            self.assertEqual(request["judgments"]["1"]["polarity"], "positive")
            matches = []
            if current_image == "B":
                matches.append({"id": "1", "relation": "direct", "cue_id": "1",
                                "application": "Muted colours with a clear subject."})
            return json.dumps({"matches": matches})

        api.complete.side_effect = respond
        result = grounded_tool.contrast_preferences(api, self.history, self.target, q,
                                                     dict.fromkeys("ABCD", {}), lambda path: path.name)
        self.assertEqual(pictures, list("ABCD"))
        self.assertEqual({label for label, rows in result["targets"].items() if rows}, {"B"})
        evidence = result["targets"]["B"][0]
        self.assertEqual((evidence["quote"], evidence["post_id"], evidence["visible_cue"]),
                         (self.quote, self.post["id"], "Observed treatment in B"))

    def test_v012_explicit_stance_requires_a_verb_governing_the_exact_feature(self):
        from aesmme_aesthetic_memory.grounded_tool import explicit_prediction_polarity

        self.assertEqual(explicit_prediction_polarity(
            "I normally go for plain backgrounds; this one is an exception.", "plain backgrounds"), "positive")
        self.assertEqual(explicit_prediction_polarity(
            "I don't like hard light, although the timing works.", "hard light"), "negative")
        self.assertEqual(explicit_prediction_polarity(
            "I don't dislike hard light, although I would try softer light.", "hard light"), "unclear")
        self.assertIsNone(explicit_prediction_polarity(
            "I prefer muted colours, but the light is harsh.", "harsh"))

    def test_v014_merges_candidates_and_preserves_a_low_ranked_exact_quote(self):
        from aesmme_aesthetic_memory import grounded_tool
        from forum_baselines.run import ranked_quote_evidence

        first = {"post_id": "P1", "quote": "I prefer clean shapes.", "before": "", "after": ""}
        second = {"post_id": "P2", "quote": "Soft light brings out the detail.", "before": "", "after": ""}
        target = {"post_id": "P3", "quote": "I like dark colours when they frame the subject.",
                  "before": "", "after": ""}
        queries = {
            "A": {"query": {"focus": "color"}, "passages": {"1": first, "2": target}},
            "B": {"query": {"focus": "light"}, "passages": {"1": second, "2": first}},
        }
        api, audit = Mock(), {}

        def rank(messages, **settings):
            data = json.loads(messages[-1]["content"])
            self.assertEqual(data["passages"], {"1": first, "2": second, "3": target})
            self.assertEqual(data["search_focus"], ["color", "light"])
            self.assertNotIn("options", data)
            return '{"1": 2, "2": 3, "3": 0}'

        api.complete.side_effect = rank
        response = grounded_tool.rank_prediction_quotes(api, "Which image would Emma like?", queries, audit=audit)
        self.assertEqual(list(response["targets"]), ["work"])
        self.assertEqual(audit["backup_ids"], ["3"])
        self.assertEqual(ranked_quote_evidence(response)[1:],
                         [{"text": passage["quote"]} for passage in (second, first, target)])

    def test_v013_reviews_every_candidate_before_matching_and_preserves_both_polarities(self):
        from aesmme_aesthetic_memory import grounded_tool

        passages = {
            str(i): {"post_id": f"P{i}", "quote": (f"I like the soft light in image {i}." if i <= 9
                                                  else f"I posted image {i} last week."),
                     "before": "", "after": ""}
            for i in range(1, 25)
        }
        passages["24"]["quote"] = "I dislike the hard light behind the subject."
        question = "How would Emma react to the lighting in this photo?"
        visual_fit = {"1": "comparable", "5": "condition_mismatch", "6": "irrelevant",
                      "7": "uncertain", "24": "comparable"}
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,fixture"}}
        api, audit, batches = Mock(), {}, []

        def respond(messages, **settings):
            schema = settings["response_format"]["json_schema"]
            blocks = messages[-1]["content"]
            data = json.loads(blocks[0]["text"])
            self.assertNotIn("options", data)
            if schema["name"] == "mam_batch_source":
                self.assertEqual(set(data), {"passages"})
                self.assertEqual(len(blocks), 1)
                pool = data["passages"]
                self.assertEqual(pool, {i: passages[i] for i in pool})
                decisions = {
                    i: {"status": "relevant" if int(i) <= 8 or i == "24" else "irrelevant",
                        "reason": "source audit detail", "scope": "lighting", "aspect": "lighting",
                        "polarity": {"24": "negative", "9": "unclear"}.get(i, "positive"),
                        "condition": "", "basis": "stated_preference"}
                    for i in pool
                }
            else:
                self.assertEqual(schema["name"], "mam_batch_visual")
                self.assertEqual(data["question"], question)
                self.assertEqual(data["search_focus"], "lighting")
                self.assertEqual(blocks[1:], [image])
                pool = data["judgments"]
                decisions = {
                    i: {"status": visual_fit.get(i, "visible"), "reason": "visual audit detail",
                        **{k: v for k, v in entry["claim"].items()},
                        "visual_cue": "" if i == "8" else "a lit subject"}
                    for i, entry in pool.items()
                }
                for i, entry in pool.items():
                    self.assertEqual(entry["passage"], passages[i])
                    self.assertNotIn("reason", entry["claim"])
            self.assertEqual(schema["schema"]["properties"]["decisions"]["required"], list(pool))
            batches.append((schema["name"], list(pool)))
            return json.dumps({"decisions": decisions})

        api.complete.side_effect = respond
        result = grounded_tool.batched_source_select(api, question, "lighting", passages, [image], audit)
        self.assertEqual([name for name, _ in batches], ["mam_batch_source"] * 4 + ["mam_batch_visual"] * 2)
        self.assertEqual([i for _, batch in batches[:4] for i in batch], list(passages))
        self.assertEqual([len(batch) for _, batch in batches], [6, 6, 6, 6, 6, 4])
        self.assertEqual(set(audit["source"]), set(passages))
        self.assertEqual(set(audit["visual"]), {str(i) for i in range(1, 10)} | {"24"})
        self.assertEqual(audit["visual"]["5"]["status"], "condition_mismatch")
        self.assertEqual(audit["selected_ids"], ["2", "3", "24"])
        self.assertEqual([(match["id"], match["polarity"]) for match in result["matches"]],
                         [("2", "positive"), ("3", "positive"), ("24", "negative")])
        self.assertNotIn("audit detail", json.dumps(result))

    def test_v013_rejects_incomplete_batch_decisions(self):
        from aesmme_aesthetic_memory import grounded_tool

        api = Mock()
        api.complete.return_value = '{"decisions":{}}'
        passages = {"1": {"post_id": self.post["id"], "quote": self.quote, "before": "", "after": ""}}
        with self.assertRaisesRegex(ValueError, "every passage ID"):
            grounded_tool.batched_source_select(api, "What would Emma like?", "colour", passages, [], {})
        api.complete.assert_called_once()

    def test_v013_caches_four_image_reviews_separately_from_answer_evidence(self):
        from forum_baselines.run import run_backend

        self.public_fixture()
        row = load_public(self.root)[0]
        options = []
        for label in "ABCD":
            path = self.root / f"{label}.png"
            path.write_bytes(label.encode())
            options.append({"label": label, "image": {"path": str(path)}})
        row["question"].update(prompt="Which image would Emma like?", options=options)
        baseline, addon = Mock(), Mock()
        baseline.retrieve.return_value = []
        api = Mock(failed_calls=0, model="fixture", base_url="local")
        visual = Mock(max_side=384)
        visual.encode.side_effect = lambda path: "data:image/png;base64," + path.stem
        model_calls, checked_images = [], []

        def respond(messages, **settings):
            name = settings["response_format"]["json_schema"]["name"]
            model_calls.append(name)
            if name == "answer":
                delivered = json.dumps(messages)
                self.assertNotIn("private audit reason", delivered)
                return '{"prediction":"C"}' if self.quote in delivered else '{"prediction":"A"}'
            blocks = messages[-1]["content"]
            if name == "image_observation":
                return json.dumps(dict.fromkeys(MODULES, "Muted colours."))
            if name == "mam_source_query":
                self.assertEqual(len(blocks), 1)
                return '{"focus":"colour","terms":["muted colours"]}'
            data = json.loads(blocks[0]["text"])
            if name == "mam_batch_source":
                self.assertEqual(len(blocks), 1)
                decision = {"status": "relevant", "reason": "private audit reason", "scope": "muted colours",
                            "aspect": "palette", "polarity": "positive", "condition": "clear subject",
                            "basis": "stated_preference"}
                return json.dumps({"decisions": dict.fromkeys(data["passages"], decision)})
            self.assertEqual(name, "mam_batch_visual")
            self.assertEqual(len(blocks), 2)
            label = blocks[1]["image_url"]["url"][-1]
            checked_images.append(label)
            status = "visible" if label == "C" else "irrelevant"
            return json.dumps({"decisions": {
                key: {**entry["claim"], "status": status, "reason": "private audit reason",
                      "visual_cue": "muted colours"} for key, entry in data["judgments"].items()
            }})

        api.complete.side_effect = respond
        options = {"mam_backend": addon, "use_mam_tool": True, "tool_version": "0.13",
                   "source_cache": self.root / "cache"}
        first = self.root / "first"
        records = run_backend([row], baseline, api, visual, first, self.root, **options)
        self.assertEqual(checked_images, list("ABCD"))
        arms = records[0]["arms"]
        self.assertEqual((arms["baseline"]["prediction"], arms["with_mam"]["prediction"]), ("A", "C"))
        trace = arms["with_mam"]["mam_tool"]
        self.assertEqual(trace["answer_evidence_sha256"], digest(trace["response"]))
        self.assertEqual(trace["response"]["targets"]["C"][0]["quote"], self.quote)
        [audit_path] = list((first / "mam_candidate_audit").glob("*.json"))
        audit = json.loads(audit_path.read_text())
        self.assertEqual(trace["candidate_audit_sha256"], digest(audit))
        self.assertEqual(audit["targets"]["C"]["source"]["1"]["reason"], "private audit reason")
        model_calls.clear()
        second = self.root / "second"
        self.assertEqual(run_backend([row], baseline, api, visual, second, self.root, **options), records)
        self.assertEqual(model_calls, ["image_observation"] * 4 + ["answer"] * 2)
        self.assertEqual(run_backend([row], baseline, api, visual, first, self.root, **options), records)

    def test_source_recall_uses_the_question_image_to_anchor_earlier_comments(self):
        from aesmme_aesthetic_memory import grounded_tool

        authored = "The colours seemed rather flat even after the rework."
        other_author = "The treatment of the colours was perfect in this picture."
        image = self.history["posts"][0]["content"][0]
        history = {
            "id": "H1",
            "posts": [
                {**self.history["posts"][0], "content": [
                    {"type": "format", "content": [image]},
                    {"type": "text", "text": other_author},
                ]},
                {**self.post, "content": [{"type": "text", "text": authored}]},
                *[{**self.post, "id": f"recent-{i}", "content": [
                    {"type": "text", "text": f"I liked the colours in a different image, version {i}."},
                ]} for i in range(30)],
            ],
        }
        question = {"prompt": "What did Emma say about the colours in this image?", "images": [image],
                    "options": [{"label": label, "text": f"Undisclosed choice {label}"} for label in "ABCD"]}
        api = Mock()
        encode = Mock(return_value="data:image/png;base64,fixture")

        def respond(messages, **settings):
            schema = settings["response_format"]["json_schema"]["name"]
            content = messages[-1]["content"]
            self.assertEqual(content[1], {"type": "image_url", "image_url": {"url": encode.return_value}})
            self.assertNotIn("Undisclosed choice", content[0]["text"])
            if schema == "mam_recall_query":
                return '{"focus":"the colours in the pictured work","terms":["colours"]}'
            self.assertEqual(schema, "mam_recall_select")
            pool = json.loads(content[0]["text"])["passages"]
            self.assertNotIn(other_author, json.dumps(pool))
            anchored = pool["1"]
            self.assertEqual(anchored["quote"], authored)
            self.assertEqual(anchored["posts_from_question_image"], 1)
            return '{"matches":[{"id":"1","scope":"The colours\nlooked flat."}]}'

        api.complete.side_effect = respond
        result = grounded_tool.source_preferences(api, history, self.target, question, None, encode, recall=True)
        [evidence] = result["targets"]["work"]
        self.assertEqual((evidence["post_id"], evidence["quote"]), (self.post["id"], authored))
        self.assertEqual(evidence["scope"], "The colours\nlooked flat.")
        encode.assert_called_once_with(Path(image["path"]))

    def test_source_evidence_from_its_own_snapshot_reaches_final_answer(self):
        from forum_baselines.run import run_backend

        self.public_fixture()
        prediction = load_public(self.root)[0]
        prediction["question"]["prompt"] = "How would Emma react to the background of this bird photo?"
        own = "I prefer a plain backdrop when the branches would compete with the bird."
        prediction["history"]["posts"][1]["content"].append({"type": "text", "text": own})
        recall = deepcopy(prediction)
        recall["question"].update(id="F1-recall", history_id="H2", prompt="Which lens did Emma say she used?",
                                  options=[{"label": label, "text": f"Private choice {label}"} for label in "ABCD"])
        recall["history"]["id"] = "H2"
        recall_quote = "I used the 50 mm lens for the photograph I shared that morning."
        recall["history"]["posts"][1]["content"] = [{"type": "text", "text": recall_quote}]
        no_evidence = deepcopy(recall)
        no_evidence["question"].update(id="F1-recall-empty", prompt="Which shutter speed did Emma use?")
        native, addon, api = Mock(), Mock(), Mock(failed_calls=0)
        native.retrieve.return_value = []
        answer_requests = []
        lookup_stages = []

        def respond(messages, **settings):
            schema = settings["response_format"]["json_schema"]["name"]
            if schema != "answer":
                lookup_stages.append(schema)
            if schema == "mam_source_query":
                return json.dumps({"terms": ["background", "backdrop", "branches"], "focus": "background"})
            if schema == "mam_source_select":
                content = messages[-1]["content"]
                request = json.loads(content if isinstance(content, str) else content[0]["text"])
                evidence_id = next(key for key, item in request["passages"].items() if item["quote"] == own)
                self.assertNotIn(recall_quote, json.dumps(request))
                return json.dumps({"matches": [{
                    "id": evidence_id, "aspect": "background", "polarity": "negative",
                    "scope": "branches competing with the bird", "condition": "if branches compete with the bird",
                    "match": "visible", "basis": "stated_preference",
                }]})
            if schema in {"mam_recall_query", "mam_recall_select"}:
                request = json.loads(messages[-1]["content"][0]["text"])
                self.assertNotIn("Private choice", json.dumps(request))
                self.assertNotIn(own, json.dumps(request))
                if schema == "mam_recall_query":
                    return json.dumps({"terms": ["50 mm", "camera lens"], "focus": "lens"})
                evidence_id = next(key for key, item in request["passages"].items()
                                   if item["quote"] == recall_quote)
                if "shutter speed" in request["question"]:
                    return json.dumps({"matches": []})
                return json.dumps({"matches": [{"id": evidence_id, "scope": "The lens was 50 mm."}]})
            self.assertEqual(schema, "answer")
            answer_requests.append(messages)
            serialized = json.dumps(messages)
            return json.dumps({"prediction": "B" if any(quote in serialized for quote in (own, recall_quote)) else "A"})

        api.complete.side_effect = respond
        output = self.root / "source_pair"
        rows = [prediction, recall, no_evidence]
        with patch("forum_baselines.run.wants_preferences", side_effect=AssertionError("uses old router")):
            records = run_backend(rows, native, api, Mock(), output, self.root,
                                  mam_backend=addon, use_mam_tool=True, tool_version="0.11")
        addon.build.assert_not_called()
        self.assertEqual(lookup_stages, ["mam_source_query", "mam_source_select", "mam_recall_query",
                                         "mam_recall_select", "mam_recall_query", "mam_recall_select"])
        self.assertEqual(len(answer_requests), 5)
        self.assertNotIn(own, json.dumps(answer_requests[0]))
        self.assertIn(own, json.dumps(answer_requests[1]))
        self.assertNotIn(own, json.dumps(answer_requests[2]))
        self.assertNotIn(own, json.dumps(answer_requests[3]))
        self.assertNotIn(recall_quote, json.dumps(answer_requests[2]))
        self.assertIn(recall_quote, json.dumps(answer_requests[3]))
        self.assertEqual(answer_requests[1][:3], answer_requests[0])
        self.assertEqual(answer_requests[3][:3], answer_requests[2])
        base, augmented = (records[0]["arms"][arm] for arm in ("baseline", "with_mam"))
        self.assertEqual(base["retrieval_sha256"], augmented["retrieval_sha256"])
        self.assertEqual((base["prediction"], augmented["prediction"]), ("A", "B"))
        tool = augmented["mam_tool"]
        self.assertEqual(tool["answer_evidence_sha256"], digest(tool["response"]))
        evidence = tool["response"]["targets"]["work"][0]
        self.assertEqual((evidence["quote"], evidence["post_id"]), (own, self.post["id"]))
        base_recall, aug_recall = (records[1]["arms"][arm] for arm in ("baseline", "with_mam"))
        self.assertEqual(base_recall["retrieval_sha256"], aug_recall["retrieval_sha256"])
        self.assertEqual((base_recall["prediction"], aug_recall["prediction"]), ("A", "B"))
        recall_trace = aug_recall["mam_tool"]
        self.assertEqual(recall_trace["answer_evidence_sha256"], digest(recall_trace["response"]))
        recall_source = recall_trace["response"]["targets"]["work"][0]
        self.assertEqual((recall_source["quote"], recall_source["post_id"]), (recall_quote, self.post["id"]))
        self.assertNotIn("polarity", recall_source)
        empty_arms = records[2]["arms"]
        self.assertEqual(empty_arms["baseline"]["raw"], empty_arms["with_mam"]["raw"])
        self.assertTrue(empty_arms["with_mam"]["mam_tool"]["called"])
        self.assertEqual(empty_arms["with_mam"]["mam_tool"]["response"]["targets"], {"work": []})
        self.assertEqual(run_backend(rows, native, api, Mock(), output, self.root,
                                     mam_backend=addon, use_mam_tool=True, tool_version="0.11"), records)
        self.assertEqual(len(answer_requests), 5)
        checkpoint = output / "answers" / (digest(prediction["question"]["id"]) + ".json")
        saved = json.loads(checkpoint.read_text())
        del saved["arms"]["with_mam"]["mam_tool"]["answer_evidence_sha256"]
        checkpoint.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
            run_backend(rows, native, api, Mock(), output, self.root, mam_backend=addon,
                        use_mam_tool=True, tool_version="0.11")

    def test_v010_keeps_original_recall_routing(self):
        from forum_baselines.run import run_backend

        self.public_fixture()
        recall = load_public(self.root)[0]
        recall["question"].update(prompt="Which lens did Emma say she used?",
                                  options=[{"label": label, "text": label} for label in "ABCD"])
        native, addon, api = Mock(), Mock(), Mock(failed_calls=0)
        native.retrieve.return_value = []
        api.complete.return_value = '{"prediction":"C"}'
        [result] = run_backend([recall], native, api, Mock(), self.root / "v010_recall", self.root,
                               mam_backend=addon, use_mam_tool=True, tool_version="0.10")
        original, paired = (result["arms"][arm] for arm in ("baseline", "with_mam"))
        self.assertEqual(paired["prediction"], original["prediction"])
        self.assertEqual(paired["mam_tool"]["route"], "event_recall")
        self.assertFalse(paired["mam_tool"]["called"])
        api.complete.assert_called_once()
        addon.build.assert_not_called()

    def test_existing_memory3_runner_uses_addon_and_baseline_stays_native(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aesmme_memory3"))
        from aesmme_memory import runner
        q = {"question_id": "F1-Q1", "user_id": "F1", "history_cutoff_session_seq": 1,
             "task": "memory_qa", "prompt": "Original query", "options": [
                 {"option_id": label, "text": label} for label in "ABCD"]}
        dataset = Mock()
        dataset.data = {"users": {"F1": {"split": "test"}}, "questions": [q]}
        dataset.support_images.return_value = set()
        dataset.image_path.return_value = self.root / "one.png"
        dataset.sessions.return_value = [{"session_seq": 1, "messages": [
            {"role": "user", "content": [{"type": "image", "image_id": "img_fixture"}, {"type": "text", "text": self.quote}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Acknowledged."}]}]}]
        profile = self.root / "profile.json"
        profile.write_text(json.dumps({"method": "memos", "llm_model": "local-test", "visual_model": "local-test"}))
        extraction = self.output(condition="")
        extraction["visual"][0]["image_ref"] = "S1-T1/image1"
        extraction["opinions"][0]["image_refs"] = ["S1-T1/image1"]
        for addon in [False, True]:
            api = Mock(failed_calls=0)
            api.complete.side_effect = lambda messages, **kwargs: (
                summary_fixture(messages) if kwargs["response_format"]["type"] == "json_schema"
                else json.dumps(extraction))
            agent = Mock()
            agent.retrieve.return_value = {"context": "native context"}
            agent.answer.return_value = ('{"prediction":"A"}', {})
            cache = Mock()
            cache.inspect.return_value = {"missing": [], "invalid": []}
            args = ["--profile", str(profile), "--output", str(self.root / ("mam" if addon else "base")), "--execute"]
            if addon:
                args += ["--aesthetic-memory", "mam"]
            with patch.object(runner, "PublicDataset", return_value=dataset), patch.object(runner, "VisualCache", return_value=cache), \
                    patch.object(runner, "verify_source", return_value={"test": "fixture"}):
                result = runner.main("memos", args, factory=lambda *a: agent, api_factory=lambda *a: api)
            self.assertEqual(result["status"], "complete")
            agent.ingest.assert_called_once()
            agent.retrieve.assert_called_once_with("Original query")
            self.assertEqual("Modular aesthetic memory" in agent.answer.call_args.args[0]["prompt"], addon)
            self.assertEqual(api.complete.call_count, 2 * int(addon))
            agent.close.assert_called_once()

    def test_cli_local_transport_end_to_end_and_incomplete_generation_rejection(self):
        from run import main
        self.public_fixture()
        extraction = self.output()
        received = []
        class Handler(BaseHTTPRequestHandler):
            finish_reason = "stop"
            def log_message(self, *args):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                response_format = body["response_format"]
                if response_format["type"] == "json_object":
                    raw = json.dumps(extraction)
                elif response_format["json_schema"]["name"] == "mam_preferences":
                    raw = summary_fixture(body["messages"])
                else:
                    raw = '{"prediction":"A"}'
                response = {"model": body["model"], "choices": [{"message": {"content": raw}, "finish_reason": self.finish_reason}]}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            for finish in ["stop", "length"]:
                Handler.finish_reason = finish
                out = self.root / finish
                argv = ["run.py", "--dataset", str(self.root), "--output", str(out), "--execute",
                        "--model", "local-fixture", "--base-url", f"http://127.0.0.1:{server.server_port}/v1"]
                with patch.object(sys, "argv", argv):
                    if finish == "stop":
                        main()
                        self.assertEqual(len(json.loads((out / "predictions.json").read_text())), 1)
                        self.assertEqual(len(received), 4)
                        first, second = received[2:]
                        self.assertEqual(first["messages"][0], second["messages"][0])
                        self.assertEqual(first["messages"][-1], second["messages"][-1])
                        self.assertNotEqual(first["messages"][1], second["messages"][1])
                        self.assertEqual(sum("Modular aesthetic memory" in json.dumps(r["messages"][1])
                                             for r in [first, second]), 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "Incomplete"):
                            main()
                        self.assertFalse((out / "predictions.json").exists())
                self.assertEqual(json.loads((out / "protocol.json").read_text())["status"], "complete" if finish == "stop" else "failed")
            self.assertTrue(all(r["model"] == "local-fixture" for r in received))
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == "__main__":
    unittest.main()
