import csv

from narrative_medicine.dataset import append_sentences, validate_dataset


def test_append_sentences_writes_header_and_unique_ids(tmp_path):
    dataset = tmp_path / "data" / "sentences.csv"

    append_sentences(dataset, "metaphor", ["Pain was a storm."])
    append_sentences(dataset, "non-rhetorical", ["The patient felt pain."])

    with dataset.open(encoding="utf-8", newline="") as dataset_file:
        rows = list(csv.DictReader(dataset_file))
    assert [row["ID"] for row in rows] == ["1", "2"]
    assert [row["Category"] for row in rows] == ["metaphor", "non-rhetorical"]
    assert [row["Notes"] for row in rows] == ["", ""]


def test_append_sentences_can_record_prompted_figure_type(tmp_path):
    dataset = tmp_path / "sentences.csv"

    append_sentences(
        dataset,
        "other_figures_of_speech",
        ["My heart beat like a drum."],
        "Prompted figure: simile",
    )

    with dataset.open(encoding="utf-8", newline="") as dataset_file:
        row = next(csv.DictReader(dataset_file))
    assert row["Notes"] == "Prompted figure: simile"


def test_validate_dataset_reports_invalid_rows_and_counts(tmp_path):
    dataset = tmp_path / "sentences.csv"
    dataset.write_text(
        "ID,Phrase,Category,Notes\n"
        "1,Pain was a storm.,metaphor,\n"
        "1,Pain was a storm.,unknown,\n",
        encoding="utf-8",
    )

    errors, counts = validate_dataset(dataset)

    assert counts["metaphor"] == 1
    assert any("duplicate ID" in error for error in errors)
    assert any("duplicate phrase" in error for error in errors)
    assert any("unsupported Category" in error for error in errors)


def test_validate_dataset_enforces_optional_class_minimum(tmp_path):
    dataset = tmp_path / "sentences.csv"
    dataset.write_text(
        "ID,Phrase,Category,Notes\n1,The pain was a storm.,metaphor,\n",
        encoding="utf-8",
    )

    errors, _ = validate_dataset(dataset, minimum_per_class=1)

    assert len(errors) == 2
    assert all("required" in error for error in errors)
