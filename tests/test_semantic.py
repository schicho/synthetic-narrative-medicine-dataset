import csv
from types import SimpleNamespace

from narrative_medicine import semantic


def test_semantic_audit_writes_scores_and_pca_details(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.csv"
    with dataset.open("w", encoding="utf-8", newline="") as dataset_file:
        writer = csv.DictWriter(
            dataset_file, fieldnames=("ID", "Phrase", "Category", "Notes")
        )
        writer.writeheader()
        writer.writerows(
            [
                {"ID": "1", "Phrase": "My heartbeat was a drum.", "Category": "metaphor"},
                {
                    "ID": "2",
                    "Phrase": "My heart beat like a drum.",
                    "Category": "other_figures_of_speech",
                },
                {
                    "ID": "3",
                    "Phrase": "My heart beat quickly.",
                    "Category": "non-rhetorical",
                },
            ]
        )

    vectors = (
        [[1.0, 0.0, 0.0]] * 4
        + [[0.0, 1.0, 0.0]] * 4
        + [[0.0, 0.0, 1.0]] * 4
        + [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )

    class FakeEmbeddings:
        def create(self, model, input):
            start = sum(len(batch) for batch in calls)
            calls.append(input)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=index, embedding=vectors[start + index])
                    for index, _ in enumerate(input)
                ]
            )

    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.embeddings = FakeEmbeddings()

    monkeypatch.setattr(semantic, "OpenAI", FakeClient)

    summary = semantic.semantic_audit(
        dataset,
        tmp_path / "reports" / "summary.json",
        tmp_path / "reports" / "details.csv",
        "fake-embedding-model",
        "http://localhost:1234/v1",
        "key",
        batch_size=5,
    )

    assert summary["row_count"] == 3
    assert summary["nearest_reference_category_agreement"] == 1
    with (tmp_path / "reports" / "details.csv").open(
        encoding="utf-8", newline=""
    ) as details_file:
        details = list(csv.DictReader(details_file))
    assert len(details) == 3
    assert details[0]["PCA_1"]
