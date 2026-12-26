import csv
import json

from narrative_medicine import cli


def test_generate_writes_provenance_without_review_workflow(tmp_path, monkeypatch):
    output = tmp_path / "metaphors.csv"
    structure_hint = "Favor action-verb metaphors, where the verb carries the image."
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
        "choose_structure_hint",
        lambda category: structure_hint if category == "metaphor" else None,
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
    assert f"Structure focus: {structure_hint}" in row["Notes"]
    assert "Review" not in row["Notes"]
    run_log = output.with_suffix(".runs.jsonl")
    assert run_log.exists()
    run_record = json.loads(run_log.read_text(encoding="utf-8"))
    assert generation_args[0][-1] == structure_hint
    assert structure_hint in run_record["prompt"]
    assert run_record["temperature"] == 0.9
    assert run_record["frequency_penalty"] == 0.2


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
