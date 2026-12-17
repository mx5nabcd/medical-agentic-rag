"""Exercise both Qwen scoring paths with synthetic vLLM HTTP responses."""

import io
import json
import math
import unittest
from unittest.mock import Mock, patch

from schema import MedicalQuery, RetrievedDocument
from stages.option_scoring import score_options


class OneLetterTransportTests(unittest.TestCase):
    def score(self, letters, fault=None):
        ids = {k: ord(k) + 100 for k in letters}
        query = MedicalQuery("q", "Which entry?", {k: f"item {k}" for k in letters},
                             ground_truth="EVALUATION_ONLY")
        docs = [RetrievedDocument("id", "pubmed", "Reference", "Evidence text", 1.0)]
        model = "Qwen/Qwen3-8B" if len(letters) == 4 else "Qwen/Qwen3-4B-Instruct-2507"
        engine = Mock(model_name=model, url="http://localhost:8000/v1/chat/completions")
        messages, requests = [], []

        def completion(body):
            prefix, allowed = body["prompt"], body["allowed_token_ids"]
            requests.append((prefix, set(allowed)))
            self.assertIn(prefix, ([8, 0], [8, 1]))
            self.assertEqual((body["max_tokens"], body["temperature"]), (1, 0))
            self.assertTrue(body["return_tokens_as_token_ids"] and body["return_token_ids"])
            self.assertFalse(body["add_special_tokens"])
            self.assertNotIn("prompt_logprobs", body)
            self.assertLessEqual(body["logprobs"], 20)

            # B falls below the raw top 20 only in the document condition.
            probs = {tid: 0.003 for tid in ids.values()}
            probs[ids[letters[-1] if prefix[-1] else "A"]] = 0.61
            if prefix[-1]:
                probs[ids["B"]] = 0.00001
            probs.update({i: 0.002 for i in range(20)})
            chosen = max(allowed, key=probs.get)
            if fault == "masked" or (fault == "masked_probe" and len(allowed) == 1):
                mass = sum(probs[t] for t in allowed)
                probs = {t: probs[t] / mass for t in allowed}
            top = sorted(probs, key=probs.get, reverse=True)[:body["logprobs"]]
            scores = {f"token_id:{t}": math.log(probs[t]) for t in [*top, chosen]}
            step = {
                "text": chr(chosen - 100), "token_ids": [chosen], "finish_reason": "length",
                "prompt_token_ids": prefix + [77] if fault == "prefix" else prefix,
                "logprobs": {"tokens": [f"token_id:{chosen}"], "top_logprobs": [scores],
                             "token_logprobs": [math.log(probs[chosen])]},
            }
            return {"choices": [step], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}

        def respond(req, **kwargs):
            body = json.loads(req.data)
            self.assertEqual(body["model"], model)
            self.assertNotIn(query.ground_truth, str(body))
            if req.full_url.endswith("/tokenize"):
                self.assertFalse(body["add_special_tokens"])
                if "messages" in body:
                    self.assertTrue(body["add_generation_prompt"])
                    self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
                    messages.append(body["messages"])
                    tokens = [8, int("Evidence text" in str(body["messages"]))]
                else:
                    tokens = [ids[body["prompt"]]]
                result = {"tokens": tokens, "count": len(tokens)}
            elif req.full_url.endswith("/detokenize"):
                result = {"prompt": chr(body["tokens"][0] - 100)}
            else:
                self.assertEqual(req.full_url, "http://localhost:8000/v1/completions")
                result = completion(body)
            return io.BytesIO(json.dumps(result).encode())

        with patch("urllib.request.urlopen", side_effect=respond):
            scored = score_options(query, docs, engine)

        base, context = messages
        self.assertEqual(base[0], context[0])
        self.assertIn(", ".join(letters), base[0]["content"])
        self.assertIn(query.question, base[1]["content"])
        evidence = "[1] Title: Reference\nEvidence text"
        self.assertIn(evidence, context[1]["content"])
        self.assertEqual(context[1]["content"].replace(evidence, ""), base[1]["content"])
        self.assertEqual(requests, [([8, 0], set(ids.values())), ([8, 1], set(ids.values())),
                                    ([8, 1], {ids["B"]})])
        self.assertEqual(engine.record_usage.call_count, len(requests))
        return scored

    def test_all_option_scores_include_raw_low_rank_letter_at_identical_prefix(self):
        for letters in ("ABCD", "ABCDEFGHIJ"):
            with self.subTest(letters=letters):
                scored = self.score(letters)
                self.assertEqual(scored.choice, letters[-1])
                for scores in (scored.base_logprobs, scored.context_logprobs):
                    self.assertEqual(set(scores), set(letters))
                self.assertAlmostEqual(scored.base_logprobs["A"], math.log(0.61))
                self.assertAlmostEqual(scored.context_logprobs["B"], math.log(0.00001))

    def test_rejects_different_prefix_and_post_mask_probabilities(self):
        for fault in ("prefix", "masked", "masked_probe"):
            with self.subTest(fault=fault), self.assertRaises((ValueError, RuntimeError)):
                self.score("ABCD", fault)
