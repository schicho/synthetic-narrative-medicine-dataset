import csv
import json

from narrative_medicine import cli
from narrative_medicine.prompts import get_modifiers


def test_generate_writes_provenance_without_review_workflow(tmp_path, monkeypatch):
    output = tmp_path / "metaphors.csv"
    modifier = next(
        modifier
        for modifier in get_modifiers("metaphor")
        if modifier.name == "action-verb"
    )
    generation_args = []

    def fake_generate(*args):
        generation_args.append(args)
        return ["My heartbeat was a drum."]

    monkeypatch.setattr(
        cli,
        "generate_sentences",
        fake_generate,
    )
    monkeypatch.setattr(
        cli,
        "choose_modifier",
        lambda category: modifier if category == "metaphor" else None,
    )

    assert (
        cli.main(
            [
                "generate",
                "metaphor",
                "1",
                "--model",
                "local-model",
                "--output",
                str(output),
            ]
        )
        == 0
    )

    with output.open(encoding="utf-8", newline="") as dataset_file:
        row = next(csv.DictReader(dataset_file))
    assert row["Notes"].startswith("Run: ")
    assert "Model: local-model" in row["Notes"]
    assert "Prompted modifier: action-verb" in row["Notes"]
    assert "Review" not in row["Notes"]
    run_log = output.with_suffix(".runs.jsonl")
    assert run_log.exists()
    run_record = json.loads(run_log.read_text(encoding="utf-8"))
    assert generation_args[0][-1] == modifier
    assert run_record["modifier"] == "action-verb"
    assert modifier.instruction in run_record["prompt"]
    assert run_record["temperature"] == 0.9
    assert run_record["frequency_penalty"] == 0.2


def test_non_rhetorical_modifier_is_recorded(tmp_path, monkeypatch):
    output = tmp_path / "literal.csv"
    modifier = next(
        modifier
        for modifier in get_modifiers("non-rhetorical")
        if modifier.name == "present-tense"
    )
    monkeypatch.setattr(
        cli,
        "generate_sentences",
        lambda *args: ["My wrist hurts when I turn it."],
    )
    monkeypatch.setattr(
        cli,
        "choose_modifier",
        lambda category: modifier if category == "non-rhetorical" else None,
    )

    assert (
        cli.main(
            [
                "generate",
                "non-rhetorical",
                "1",
                "--model",
                "local-model",
                "--output",
                str(output),
            ]
        )
        == 0
    )

    with output.open(encoding="utf-8", newline="") as dataset_file:
        row = next(csv.DictReader(dataset_file))
    assert "Prompted modifier: present-tense" in row["Notes"]

    run_log = output.with_suffix(".runs.jsonl")
    run_record = json.loads(run_log.read_text(encoding="utf-8"))
    assert f"Modifier for this batch: {modifier.instruction}" in run_record["prompt"]


def test_other_figure_modifier_is_selected_and_recorded(tmp_path, monkeypatch):
    output = tmp_path / "figures.csv"
    modifier = next(
        modifier
        for modifier in get_modifiers("other_figures_of_speech")
        if modifier.name == "simile"
    )
    monkeypatch.setattr(
        cli,
        "generate_sentences",
        lambda *args: ["My knee moved like a hinge."],
    )
    monkeypatch.setattr(
        cli,
        "choose_modifier",
        lambda category: modifier if category == "other_figures_of_speech" else None,
    )

    assert (
        cli.main(
            [
                "generate",
                "other_figures_of_speech",
                "1",
                "--model",
                "local-model",
                "--output",
                str(output),
            ]
        )
        == 0
    )

    with output.open(encoding="utf-8", newline="") as dataset_file:
        row = next(csv.DictReader(dataset_file))
    assert "Prompted modifier: simile" in row["Notes"]

    run_log = output.with_suffix(".runs.jsonl")
    run_record = json.loads(run_log.read_text(encoding="utf-8"))
    assert run_record["modifier"] == "simile"
    assert run_record["figure_type"] == "simile"


def test_train_accepts_unreviewed_csv_without_override(tmp_path, monkeypatch):
    dataset = tmp_path / "pilot.csv"
    with dataset.open("w", encoding="utf-8", newline="") as dataset_file:
        writer = csv.DictWriter(
            dataset_file, fieldnames=("ID", "Phrase", "Category", "Notes")
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "ID": "1",
                    "Phrase": "Pain was a storm.",
                    "Category": "metaphor",
                    "Notes": "",
                },
                {
                    "ID": "2",
                    "Phrase": "My heart beat like a drum.",
                    "Category": "other_figures_of_speech",
                    "Notes": "",
                },
                {
                    "ID": "3",
                    "Phrase": "I felt pain in my chest.",
                    "Category": "non-rhetorical",
                    "Notes": "",
                },
            ]
        )

    called = False

    def fake_evaluate(phrases, labels, test_size, random_state, groups):
        nonlocal called
        called = True
        assert len(phrases) == len(labels) == len(groups) == 3
        return {"accuracy": 1.0}

    monkeypatch.setattr(cli, "evaluate_classifier", fake_evaluate)

    assert cli.main(["train", str(dataset)]) == 0
    assert called


def test_review_commands_are_not_available():
    choices = cli._parser()._subparsers._group_actions[0].choices

    assert "review" not in choices
    assert "finalize" not in choices
