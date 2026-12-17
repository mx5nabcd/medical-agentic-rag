"""Synthetic checks for the shared probability ratio and both routing decisions."""
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from run_4b_dual_full_pipeline import process_single_case, read_previous_results
from schema import CoTReport, ConflictDiagnosis, MedicalQuery, RAGReport, RetrievedDocument, Stage2Output
from stages.option_scoring import SCORING_METHOD, select_option
from stages.stage3_refinement import OptionRefiner
from stages.stage4_consensus import ConsensusJudge
from verify_stage1 import evaluate_single_query


def scores(**probabilities):
    return {k: math.log(v) for k, v in probabilities.items()}


BASE = scores(A=.76, B=.04, C=.03, D=.02)
STRONG = scores(A=.01, B=.005, C=.01, D=.84)
WEAK = scores(A=.01, B=.005, C=.01, D=.76)


class OptionRuleTests(unittest.TestCase):
    def test_strict_threshold_and_third_choice_only_in_denominator(self):
        for p, expected in [(.76, "A"), (.80, "A"), (.84, "D")]:
            with self.subTest(p=p):
                # R = p / (sqrt(.01) + sqrt(.01))**2 = p / .04
                result = select_option(BASE, scores(A=.01, B=.005, C=.01, D=p))
                self.assertAlmostEqual(result.ratio, p / .04)
                self.assertEqual(result.alternative, "C")
                self.assertEqual(result.choice, expected)
                self.assertEqual((result.base_choice, result.context_choice), ("A", "D"))

    def test_all_three_terms_use_context_and_highest_other_option(self):
        result = select_option(BASE, scores(A=.001, B=.004, C=.09, D=.81))
        self.assertEqual(result.alternative, "C")
        self.assertAlmostEqual(result.ratio, .81 / (math.sqrt(.001) + math.sqrt(.09)) ** 2)
        self.assertEqual(result.choice, "A")

    def test_tied_heads_prefer_document_answer_then_question_order(self):
        result = select_option(scores(C=.4, A=.4, B=.1), scores(B=.1, A=.4, C=.4))
        self.assertEqual(result.choice, "C")
        self.assertIsNone(result.ratio)
        tied = select_option(scores(A=.4, B=.4, C=.1), scores(A=.1, B=.7, C=.1))
        self.assertEqual(tied.choice, "B")
        self.assertEqual(tied.strategy, "agreement")
        self.assertIsNone(tied.alternative)

    def test_handles_very_small_probabilities_without_nonfinite_json(self):
        result = select_option(BASE, dict(A=-1000., B=-1200., C=-1300., D=-0.1))
        self.assertEqual(result.choice, "D")
        self.assertGreater(result.log_ratio, 900)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_incomplete_or_invalid_scores_are_not_replaced_by_constants(self):
        for broken in (dict(A=-1.), dict(STRONG, B=-9999.), dict(STRONG, C=math.nan),
                       dict(STRONG, D=.01), dict(STRONG, A=-.1)):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                select_option(BASE, broken)
        with self.assertRaises(ValueError):
            select_option(scores(A=.6, B=.1), scores(A=.1, B=.6))


class RoutingTests(unittest.TestCase):
    options = {k: f"item {k}" for k in BASE}
    doc = RetrievedDocument("id", "pubmed", "Title", "Supplementary text", 1.)

    def test_8b_checks_corrected_choice_against_initial_internal_answer(self):
        query = MedicalQuery("q", "Question?", self.options, "B")
        for context, expected in ((WEAK, "A"), (STRONG, "B")):
            with self.subTest(context=context):
                engine = Mock(spec=["generate"])
                engine.generate.side_effect = ["Clinical Evidence Analysis: Explanation",
                                               "Evidence Analysis: More\nDiagnosis Conclusion: (B) item B"]
                generator = Mock(llm_engine=engine)
                generator.generate_cot.return_value = CoTReport(final_choice="A")
                generator.generate_rag.return_value = RAGReport(final_choice="D")
                diagnoser = Mock()
                diagnosis = ConflictDiagnosis(True, conflict_queries=["first", "second"])
                diagnoser.run.side_effect = lambda first: Stage2Output(first, diagnosis)
                retriever = Mock()
                retriever.retrieve_and_rerank.return_value = [self.doc]
                refiner = OptionRefiner(retriever=retriever, llm_engine=engine)
                decision = select_option(BASE, context)
                with patch("stages.stage3_refinement.score_options", return_value=decision) as score:
                    with redirect_stdout(io.StringIO()):
                        row = evaluate_single_query(query, generator, ConsensusJudge(llm_engine=engine),
                                                    diagnoser, None, SimpleNamespace(mode="full"), refiner)
                score.assert_called_once_with(query, [self.doc], engine)
                self.assertEqual(row["corrected_choice"], decision.choice)
                self.assertEqual(row["final_choice"], expected)
                self.assertEqual(row["option_scoring"], decision.to_dict())
                self.assertEqual(engine.generate.call_count, 1 if decision.choice == "A" else 2)

    def test_dual_corrects_only_disagreements_without_final_reinference(self):
        item = dict(id="q", question="Question?", options=self.options, answer_idx="C")
        for qwen_choice in ("A", "B"):
            with self.subTest(qwen_choice=qwen_choice):
                med, qwen, retriever = Mock(), Mock(), Mock()
                med.generate.return_value = r"\boxed{A}"
                qwen.generate.side_effect = [f"Diagnosis Candidate: ({qwen_choice})",
                                             '[Query 1] "one"\n[Query 2] "two"']
                retriever.retrieve_and_rerank.return_value = [self.doc]
                decision = select_option(BASE, STRONG)
                with patch("run_4b_dual_full_pipeline.score_options", return_value=decision) as score:
                    row = process_single_case(item, med, qwen, retriever)
                self.assertEqual(row["option_scoring_method"], SCORING_METHOD)
                if qwen_choice == "A":
                    score.assert_not_called()
                    self.assertIsNone(row["option_scoring"])
                    self.assertEqual(row["final_choice"], "A")
                else:
                    score.assert_called_once_with(MedicalQuery("q", "Question?", self.options), [self.doc], qwen)
                    self.assertEqual(row["final_choice"], "D")
                    self.assertEqual(row["option_scoring"], decision.to_dict())
                    self.assertEqual(qwen.generate.call_count, 2)

    def test_dual_resume_does_not_mix_previous_scoring_method(self):
        item = dict(id="q", question="Question?", options=self.options, answer_idx="C")
        record = dict(query_id="q", question="Question?", options=self.options, ground_truth="C",
                      is_correct=False, case_type="agreement_early_exit", final_choice="A")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.jsonl"
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "scoring method"):
                read_previous_results(path, {"q": item})
            record["option_scoring_method"] = SCORING_METHOD
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(read_previous_results(path, {"q": item})["q"], record)


if __name__ == "__main__":
    unittest.main()
