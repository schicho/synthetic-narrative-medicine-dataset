import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from openai import OpenAI
from sklearn.decomposition import PCA

from narrative_medicine.dataset import CATEGORIES

REFERENCE_SENTENCES = {
    "metaphor": [
        "The pain was a storm that would not let up.",
        "The pain was a clamp around my ribs.",
        "My heartbeat was a drum in my chest.",
        "Anxiety knotted my stomach.",
    ],
    "other_figures_of_speech": [
        "My heart was beating like a drum during a march.",
        "I waited a million years for someone to explain the test result.",
        "How many more times do I have to say that it still hurts?",
        "I needed answers, I needed reassurance, I needed someone to listen.",
    ],
    "non-rhetorical": [
        "The patient described pain localised in the chest.",
        "I felt pain in my lower back while sitting.",
        "The nurse asked me to describe when the pain started.",
        "I noticed my heart beating faster during the test.",
    ],
}


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embedding response contains a zero vector.")
    return dot / (left_norm * right_norm)


def semantic_audit(
    dataset: Path,
    summary_path: Path,
    details_path: Path,
    model: str,
    base_url: str,
    api_key: str,
    batch_size: int = 64,
) -> dict[str, object]:
    if batch_size < 1:
        raise ValueError("Embedding batch size must be at least 1.")
    if summary_path.resolve() == details_path.resolve():
        raise ValueError("Semantic summary and details must use different paths.")
    with dataset.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        if reader.fieldnames is None or any(
            column not in reader.fieldnames for column in ("ID", "Phrase", "Category")
        ):
            raise ValueError(
                f"{dataset} must contain ID, Phrase, and Category columns."
            )
        rows = list(reader)

    if not rows:
        raise ValueError("Cannot run semantic audit on an empty dataset.")
    for row_number, row in enumerate(rows, start=2):
        if row.get("Category") not in CATEGORIES:
            raise ValueError(
                f"Row {row_number}: unsupported category {row.get('Category')!r}."
            )
        if not (row.get("Phrase") or "").strip():
            raise ValueError(f"Row {row_number}: Phrase is empty.")

    reference_texts = [
        sentence
        for category in CATEGORIES
        for sentence in REFERENCE_SENTENCES[category]
    ]
    all_texts = reference_texts + [row["Phrase"] for row in rows]
    client = OpenAI(base_url=base_url, api_key=api_key)
    embeddings: list[list[float]] = []
    for start in range(0, len(all_texts), batch_size):
        response = client.embeddings.create(
            model=model,
            input=all_texts[start : start + batch_size],
        )
        embeddings.extend(
            item.embedding for item in sorted(response.data, key=lambda item: item.index)
        )
    if len(embeddings) != len(all_texts):
        raise ValueError("Embedding API returned an unexpected number of vectors.")

    dimensions = len(embeddings[0])
    if not dimensions or any(len(vector) != dimensions for vector in embeddings):
        raise ValueError("Embedding API returned vectors with inconsistent dimensions.")

    references_by_category: dict[str, list[list[float]]] = {}
    offset = 0
    for category in CATEGORIES:
        reference_count = len(REFERENCE_SENTENCES[category])
        references_by_category[category] = embeddings[offset : offset + reference_count]
        offset += reference_count

    centroids: dict[str, list[float]] = {}
    for category, vectors in references_by_category.items():
        centroids[category] = [
            sum(vector[index] for vector in vectors) / len(vectors)
            for index in range(dimensions)
        ]

    row_embeddings = embeddings[len(reference_texts) :]
    summaries: dict[str, dict[str, float | int]] = {
        category: {"count": 0, "target_similarity_sum": 0.0, "nearest_anchor_match": 0}
        for category in CATEGORIES
    }
    detail_rows: list[dict[str, object]] = []
    for row, vector in zip(rows, row_embeddings, strict=True):
        similarities = {
            category: _cosine(vector, centroid)
            for category, centroid in centroids.items()
        }
        intended = row["Category"]
        nearest = max(similarities, key=similarities.__getitem__)
        summary = summaries[intended]
        summary["count"] += 1
        summary["target_similarity_sum"] += similarities[intended]
        summary["nearest_anchor_match"] += nearest == intended
        detail_rows.append(
            {
                "ID": row.get("ID", ""),
                "Category": intended,
                "Target_reference_similarity": similarities[intended],
                "Nearest_reference_category": nearest,
                "Nearest_reference_similarity": similarities[nearest],
                "Reference_margin": similarities[intended]
                - max(
                    score for category, score in similarities.items()
                    if category != intended
                ),
            }
        )

    summary_result: dict[str, object] = {
        "dataset": str(dataset),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "embedding_model": model,
        "reference_set_version": "v1",
        "row_count": len(rows),
        "reference_sentences_per_category": {
            category: len(sentences)
            for category, sentences in REFERENCE_SENTENCES.items()
        },
        "nearest_reference_category_agreement": sum(
            int(summary["nearest_anchor_match"]) for summary in summaries.values()
        )
        / len(rows),
        "per_category": {
            category: {
                "count": summary["count"],
                "mean_target_reference_similarity": (
                    summary["target_similarity_sum"] / summary["count"]
                    if summary["count"]
                    else None
                ),
                "reference_category_agreement": (
                    summary["nearest_anchor_match"] / summary["count"]
                    if summary["count"]
                    else None
                ),
            }
            for category, summary in summaries.items()
        },
        "interpretation": (
            "Exploratory embedding similarity to fixed reference sentences. "
            "This does not verify rhetorical labels and must not replace "
            "human review; calibrate against reviewed examples."
        ),
    }

    coordinates = PCA(
        n_components=2,
        random_state=0,
    ).fit_transform(row_embeddings) if len(row_embeddings) >= 2 else None
    if coordinates is not None:
        for detail, coordinate in zip(detail_rows, coordinates, strict=True):
            detail["PCA_1"] = float(coordinate[0])
            detail["PCA_2"] = float(coordinate[1])
    else:
        for detail in detail_rows:
            detail["PCA_1"] = ""
            detail["PCA_2"] = ""

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary_result, indent=2) + "\n", encoding="utf-8"
    )
    details_path.parent.mkdir(parents=True, exist_ok=True)
    with details_path.open("w", encoding="utf-8", newline="") as details_file:
        writer = csv.DictWriter(
            details_file,
            fieldnames=(
                "ID",
                "Category",
                "Target_reference_similarity",
                "Nearest_reference_category",
                "Nearest_reference_similarity",
                "Reference_margin",
                "PCA_1",
                "PCA_2",
            ),
        )
        writer.writeheader()
        writer.writerows(detail_rows)
    return summary_result
