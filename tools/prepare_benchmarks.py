"""Prepare one benchmark in the input format used by the two evaluation runners."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from string import ascii_uppercase


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_NAMES = {
    "medqa": "medqa_test.json",
    "medmcqa": "medmcqa_test.json",
    "mmlu_pro_health": "mmlu_pro_health_test.json",
}
MMLU_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"


def required_text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty text in {key!r}")
    return value


def convert_row(dataset, row, index):
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    if dataset == "mmlu_pro_health" and required_text(row, "category").lower() != "health":
        return None
    question = required_text(row, "question")

    if dataset == "medqa":
        options = row.get("options")
        if not isinstance(options, dict) or set(options) != set("ABCD"):
            raise ValueError("expected English MedQA 4_options with choice labels A through D")
        for letter in "ABCD":
            required_text(options, letter)
        if required_text(row, "answer_idx") not in options:
            raise ValueError("answer_idx must be one of the option labels")
        return {**row, "id": f"medqa_{index}"}

    if dataset == "medmcqa":
        required_text(row, "id")
        for key in ("opa", "opb", "opc", "opd"):
            required_text(row, key)
        correct = row.get("cop")
        if type(correct) is not int or not 0 <= correct <= 3:
            raise ValueError("expected Hugging Face MedMCQA cop in the range 0 through 3")
        return {**row, "cop": correct + 1}

    choices = row.get("options")
    if not isinstance(choices, list) or not 2 <= len(choices) <= 10:
        raise ValueError("expected two through ten MMLU-Pro options")
    if any(not isinstance(value, str) or not value.strip() for value in choices):
        raise ValueError("MMLU-Pro option text must be nonempty")
    options = dict(zip(ascii_uppercase, choices))
    answer = required_text(row, "answer")
    answer_index = row.get("answer_index")
    if (answer not in options or type(answer_index) is not int
            or answer_index != ascii_uppercase.index(answer)):
        raise ValueError("MMLU-Pro answer and answer_index must identify the same option")
    question_id = row.get("question_id")
    if type(question_id) is not int or question_id < 0:
        raise ValueError("expected a nonnegative integer question_id")
    return {
        "id": f"mmlu_pro_{question_id}", "question_id": question_id,
        "category": row["category"], "subset": row["category"], "src": row.get("src"),
        "question": question, "options": options, "choices": choices,
        "answer": answer, "answer_index": answer_index,
    }


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, line {line_number}: {error.msg}") from error


def load_source(args):
    if args.dataset == "medqa":
        return read_jsonl(args.medqa_input)
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ValueError("install the 'datasets' package to fetch this benchmark") from error
    if args.dataset == "medmcqa":
        return load_dataset("openlifescienceai/medmcqa", split="validation", revision=args.revision)
    return load_dataset("TIGER-Lab/MMLU-Pro", split="test", revision=args.revision or MMLU_REVISION)


def save_benchmark(dataset, rows, destination):
    records = []
    seen = set()
    for index, row in enumerate(rows):
        try:
            record = convert_row(dataset, row, index)
            if record is None:
                continue
            if record["id"] in seen:
                raise ValueError(f"duplicate question ID {record['id']!r}")
        except ValueError as error:
            raise ValueError(f"{dataset}, source row {index + 1}: {error}") from error
        seen.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"no matching {dataset} records")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        dir=destination.parent, mode="w", encoding="utf-8", delete=False
    )
    try:
        with temporary as stream:
            if dataset == "mmlu_pro_health":
                json.dump(records, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            else:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        # Installing a hard link is atomic and also refuses concurrent overwrites.
        os.link(temporary.name, destination)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=OUTPUT_NAMES)
    parser.add_argument("--medqa-input", type=Path, help="upstream MedQA English 4_options test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR, help="defaults to data/ in the repository")
    parser.add_argument("--revision", help="optional Hugging Face revision for MedMCQA or MMLU-Pro")
    args = parser.parse_args()
    if args.dataset == "medqa" and (args.medqa_input is None or args.revision):
        parser.error("medqa requires --medqa-input and uses a local JSONL file")
    if args.dataset != "medqa" and args.medqa_input is not None:
        parser.error("--medqa-input applies only to medqa")
    destination = args.output_dir / OUTPUT_NAMES[args.dataset]
    if destination.exists():
        parser.exit(1, f"Output already exists: {destination}\n")
    try:
        count = save_benchmark(args.dataset, load_source(args), destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare benchmark: {error}\n")
    print(f"Prepared {count} {args.dataset} records in {destination}")


if __name__ == "__main__":
    main()
