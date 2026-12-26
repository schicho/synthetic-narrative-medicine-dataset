import argparse
import csv
import json
import os
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from openai import OpenAIError

from narrative_medicine.classifier import evaluate_classifier
from narrative_medicine.dataset import (
    CATEGORIES,
    append_sentences,
    feature_balance,
    validate_dataset,
)
from narrative_medicine.generation import (
    FREQUENCY_PENALTY,
    TEMPERATURE,
    generate_sentences,
)
from narrative_medicine.prompts import (
    OTHER_FIGURE_TYPES,
    build_prompt,
    choose_structure_hint,
)
from narrative_medicine.semantic import semantic_audit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="narrative-medicine",
        description="Generate, validate, and evaluate the synthetic dataset.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Generate a CSV batch via LM Studio.")
    generate.add_argument("category", choices=CATEGORIES)
    generate.add_argument("count", type=int)
    generate.add_argument(
        "--figure-type",
        choices=OTHER_FIGURE_TYPES,
        help=(
            "Required for other_figures_of_speech; identifies the intended "
            "device and is recorded in Notes."
        ),
    )
    generate.add_argument("--model", required=True, help="Model identifier served by LM Studio.")
    generate.add_argument(
        "--base-url",
        default=os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
    )
    generate.add_argument("--api-key", default=os.environ.get("LMSTUDIO_API_KEY", "lm-studio"))
    generate.add_argument(
        "--output",
        type=Path,
        default=Path("data/drafts/synthetic_dataset.csv"),
        help="CSV output path. Review generated rows manually in the CSV.",
    )

    validate = commands.add_parser("validate", help="Check the CSV schema and labels.")
    validate.add_argument("dataset", type=Path)
    validate.add_argument("--minimum-per-class", type=int, default=0)
    balance = commands.add_parser(
        "balance", help="Summarize class, subtype, and linguistic-feature balance."
    )
    balance.add_argument("dataset", type=Path)

    semantic = commands.add_parser(
        "semantic-audit",
        help="Compare dataset sentences with fixed anchors using local embeddings.",
    )
    semantic.add_argument("dataset", type=Path)
    semantic.add_argument(
        "--embedding-model",
        default="text-embedding-nomic-embed-text-v1.5",
    )
    semantic.add_argument(
        "--base-url",
        default=os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
    )
    semantic.add_argument("--api-key", default=os.environ.get("LMSTUDIO_API_KEY", "lm-studio"))
    semantic.add_argument("--summary", type=Path, default=Path("reports/semantic-audit.json"))
    semantic.add_argument("--details", type=Path, default=Path("reports/semantic-audit.csv"))

    train = commands.add_parser("train", help="Evaluate a TF-IDF logistic-regression baseline.")
    train.add_argument("dataset", type=Path)
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--random-state", type=int, default=42)
    train.add_argument("--report", type=Path)
    return parser


def _read_training_data(path: Path) -> tuple[list[str], list[str], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        if reader.fieldnames is None or any(
            column not in reader.fieldnames for column in ("Phrase", "Category")
        ):
            raise ValueError(f"{path} must contain Phrase and Category columns.")
        phrases: list[str] = []
        labels: list[str] = []
        groups: list[str] = []
        for row_number, row in enumerate(reader, start=2):
            phrase = (row.get("Phrase") or "").strip()
            category = (row.get("Category") or "").strip()
            if not phrase or category not in CATEGORIES:
                raise ValueError("Dataset contains an empty phrase or invalid category.")
            phrases.append(phrase)
            labels.append(category)
            run_id = re.search(r"(?:^|;\s*)Run: ([^;]+)", row.get("Notes") or "")
            groups.append(
                run_id.group(1).strip() if run_id else f"row-{row_number}"
            )
    return phrases, labels, groups


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "generate":
            run_id = str(uuid.uuid4())
            structure_hint = choose_structure_hint(args.category)
            sentences = generate_sentences(
                args.category,
                args.count,
                args.model,
                args.base_url,
                args.api_key,
                args.figure_type,
                structure_hint,
            )
            prompt = build_prompt(
                args.category,
                args.count,
                args.figure_type,
                structure_hint,
            )
            note_parts = [
                f"Run: {run_id}",
                f"Model: {args.model}",
            ]
            if args.figure_type:
                note_parts.insert(1, f"Prompted figure: {args.figure_type}")
            if structure_hint:
                note_parts.insert(1, f"Structure focus: {structure_hint}")
            notes = "; ".join(note_parts)
            append_sentences(args.output, args.category, sentences, notes)
            run_record = {
                "run_id": run_id,
                "created_at_utc": datetime.now(UTC).isoformat(),
                "model": args.model,
                "category": args.category,
                "figure_type": args.figure_type,
                "count_requested": args.count,
                "count_returned": len(sentences),
                "temperature": TEMPERATURE,
                "frequency_penalty": FREQUENCY_PENALTY,
                "base_url": args.base_url,
                "prompt": prompt,
                "output": str(args.output),
            }
            run_log = args.output.with_suffix(".runs.jsonl")
            run_log.parent.mkdir(parents=True, exist_ok=True)
            with run_log.open("a", encoding="utf-8") as run_file:
                run_file.write(json.dumps(run_record, ensure_ascii=False) + "\n")
            print(
                f"Appended {len(sentences)} draft rows to {args.output}; "
                f"generation details: {run_log}. Manually inspect the CSV before use."
            )
        elif args.command == "validate":
            errors, counts = validate_dataset(
                args.dataset,
                args.minimum_per_class,
            )
            print(json.dumps({"counts": counts, "errors": errors}, indent=2))
            if errors:
                return 1
        elif args.command == "balance":
            print(json.dumps(feature_balance(args.dataset), indent=2))
        elif args.command == "semantic-audit":
            report = semantic_audit(
                args.dataset,
                args.summary,
                args.details,
                args.embedding_model,
                args.base_url,
                args.api_key,
            )
            print(json.dumps(report, indent=2))
        elif args.command == "train":
            phrases, labels, groups = _read_training_data(args.dataset)
            report = evaluate_classifier(
                phrases,
                labels,
                args.test_size,
                args.random_state,
                groups=groups,
            )
            report_json = json.dumps(report, indent=2)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(report_json + "\n", encoding="utf-8")
                print(f"Saved evaluation report to {args.report}.")
            print(report_json)
    except (OSError, ValueError, OpenAIError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
