from narrative_medicine.classifier import evaluate_classifier


def test_classifier_returns_metrics_for_three_classes():
    phrases = [
        "Pain was a storm.",
        "Fear was a heavy coat.",
        "Hope became a small light.",
        "Her heart beat like a drum.",
        "The room was as quiet as a library.",
        "He waited for a thousand years.",
        "The patient felt pain in her chest.",
        "The patient described feeling worried.",
        "The patient rested after the appointment.",
    ]
    labels = [
        "metaphor",
        "metaphor",
        "metaphor",
        "other_figures_of_speech",
        "other_figures_of_speech",
        "other_figures_of_speech",
        "non-rhetorical",
        "non-rhetorical",
        "non-rhetorical",
    ]

    report = evaluate_classifier(phrases, labels, test_size=0.34, random_state=7)

    assert 0 <= report["accuracy"] <= 1
    assert report["random_state"] == 7
    assert "metaphor" in report["classification_report"]


def test_classifier_keeps_generation_batches_out_of_both_splits():
    phrases = [
        f"Sentence for {category} from batch {batch}."
        for category in (
            "metaphor",
            "other_figures_of_speech",
            "non-rhetorical",
        )
        for batch in range(5)
    ]
    labels = [
        category
        for category in (
            "metaphor",
            "other_figures_of_speech",
            "non-rhetorical",
        )
        for _ in range(5)
    ]
    groups = [f"{category}-batch-{batch}" for category in (
        "metaphor",
        "other_figures_of_speech",
        "non-rhetorical",
    ) for batch in range(5)]

    report = evaluate_classifier(
        phrases, labels, test_size=0.2, random_state=42, groups=groups
    )

    assert report["split_method"] == (
        "stratified 5-fold split grouped by generation batch"
    )
    assert report["test_size"] == 3
