import csv

from narrative_medicine.dataset import feature_balance


def test_feature_balance_reports_class_subtype_and_linguistic_features(tmp_path):
    dataset = tmp_path / "dataset.csv"
    with dataset.open("w", encoding="utf-8", newline="") as dataset_file:
        writer = csv.DictWriter(
            dataset_file, fieldnames=("ID", "Phrase", "Category", "Notes")
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "ID": "1",
                    "Phrase": "I did not sleep.",
                    "Category": "other_figures_of_speech",
                    "Notes": "Prompted modifier: rhetorical-question",
                },
                {
                    "ID": "2",
                    "Phrase": "The patient rested.",
                    "Category": "non-rhetorical",
                    "Notes": "",
                },
            ]
        )

    report = feature_balance(dataset)

    figures = report["other_figures_of_speech"]
    assert figures["count"] == 1
    assert figures["prompted_figure_counts"] == {"rhetorical-question": 1}
    assert figures["first_person_rate"] == 1
    assert figures["negation_rate"] == 1
    assert report["non-rhetorical"]["count"] == 1
