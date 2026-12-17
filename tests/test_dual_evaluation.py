"""Regression checks for benchmark answer keys and resuming a dual-model evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from run_4b_dual_full_pipeline import (
    benchmark_options,
    ground_truth_choice,
    load_benchmark_items,
    process_single_case,
    read_previous_results,
)


class DualEvaluationTests(unittest.TestCase):
    def test_medqa_uses_answer_key_even_if_answer_text_looks_like_a_letter(self):
        item = {
            "id": "example",
            "question": "Which entry contains the letter A?",
            "options": {"A": "X", "B": "A", "C": "Y", "D": "Z"},
            "answer": "A",
            "answer_idx": "B",
        }
        med = Mock()
        med.generate.return_value = r"\boxed{B}"
        qwen = Mock()
        qwen.generate.return_value = "Diagnosis Candidate: (B)"
        retriever = Mock()
        result = process_single_case(item, med, qwen, retriever)
        self.assertEqual(result["ground_truth"], "B")
        self.assertTrue(result["is_correct"])
        retriever.retrieve_and_rerank.assert_not_called()

    def test_medmcqa_and_mmlu_keys(self):
        medmcqa = dict(opa="first", opb="second", opc="third", opd="fourth", cop=4)
        self.assertEqual(ground_truth_choice(medmcqa, benchmark_options(medmcqa)), "D")
        medmcqa["cop"] = 0
        with self.assertRaises(ValueError):
            ground_truth_choice(medmcqa, benchmark_options(medmcqa))
        mmlu = {"options": {k: f"entry {k}" for k in "ABCDEFGHIJ"}, "answer": "J"}
        self.assertEqual(ground_truth_choice(mmlu, benchmark_options(mmlu)), "J")

    def test_resume_rejects_a_different_question_with_the_same_generated_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data = Path(temp_dir, "inputs.jsonl")
            row = {"question": "First?", "options": {"A": "one", "B": "two"}, "answer": "B"}
            data.write_text(json.dumps(row) + "\n", encoding="utf-8")
            items = load_benchmark_items(data)
            output = Path(temp_dir, "results.jsonl")
            record = dict(query_id="case_0", question="Other?", options=row["options"], ground_truth="B")
            output.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different dataset"):
                read_previous_results(output, items)


if __name__ == "__main__":
    unittest.main()
