from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline

from narrative_medicine.dataset import CATEGORIES


def evaluate_classifier(
    phrases: list[str],
    labels: list[str],
    test_size: float,
    random_state: int,
    groups: list[str] | None = None,
) -> dict[str, object]:
    if len(phrases) != len(labels):
        raise ValueError("Phrases and labels must have the same number of rows.")
    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")
    if any(category not in CATEGORIES for category in labels):
        raise ValueError("Labels contain an unsupported category.")
    if groups is not None and len(groups) != len(phrases):
        raise ValueError("Groups and phrases must have the same number of rows.")
    counts = {category: labels.count(category) for category in CATEGORIES}
    if any(count < 2 for count in counts.values()):
        raise ValueError("At least two rows per category are required.")

    if groups is None:
        train_indices, test_indices = train_test_split(
            list(range(len(phrases))),
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
        split_method = "stratified random row split"
    else:
        group_counts = {
            category: len(
                {
                    group
                    for group, label in zip(groups, labels, strict=True)
                    if label == category
                }
            )
            for category in CATEGORIES
        }
        if any(group_count < 5 for group_count in group_counts.values()):
            raise ValueError(
                "Grouped evaluation requires at least 5 distinct generation "
                f"batches per category; found {group_counts}."
            )
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=random_state
        )
        folds = list(splitter.split(phrases, labels, groups))
        all_categories = set(CATEGORIES)
        valid_folds = [
            (train, test)
            for train, test in folds
            if {labels[index] for index in train} == all_categories
            and {labels[index] for index in test} == all_categories
        ]
        if not valid_folds:
            raise ValueError(
                "Could not create a grouped train/test split containing every "
                "category in both partitions."
            )
        train_indices, test_indices = min(
            valid_folds,
            key=lambda split: abs(len(split[1]) / len(phrases) - test_size),
        )
        split_method = "stratified 5-fold split grouped by generation batch"

    train_phrases = [phrases[index] for index in train_indices]
    test_phrases = [phrases[index] for index in test_indices]
    train_labels = [labels[index] for index in train_indices]
    test_labels = [labels[index] for index in test_indices]
    if groups is not None:
        train_groups = {groups[index] for index in train_indices}
        test_groups = {groups[index] for index in test_indices}
        if train_groups & test_groups:
            raise ValueError("Generation batches leaked across train and test.")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1),
        LogisticRegression(max_iter=1000, random_state=random_state),
    )
    model.fit(train_phrases, train_labels)
    predictions = model.predict(test_phrases)
    return {
        "accuracy": accuracy_score(test_labels, predictions),
        "test_size": len(test_labels),
        "train_size": len(train_labels),
        "random_state": random_state,
        "split_method": split_method,
        "classification_report": classification_report(
            test_labels,
            predictions,
            labels=list(CATEGORIES),
            output_dict=True,
            zero_division=0,
        ),
    }
