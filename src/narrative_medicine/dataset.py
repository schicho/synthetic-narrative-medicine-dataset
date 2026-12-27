import csv
import re
from collections import Counter
from pathlib import Path

CATEGORIES = (
    "metaphor",
    "other_figures_of_speech",
    "non-rhetorical",
)
CSV_COLUMNS = ("ID", "Phrase", "Category", "Notes")
_PROMPTED_FIGURE = re.compile(
    r"(?:^|;\s*)(?:Prompted figure|Prompted modifier): ([^;]+)"
)
_TOKEN = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
_NEGATION = {
    "no",
    "not",
    "never",
    "neither",
    "nor",
    "cannot",
    "can't",
    "couldn't",
    "didn't",
    "doesn't",
    "don't",
    "isn't",
    "wasn't",
    "weren't",
    "won't",
    "wouldn't",
}


def validate_dataset(
    path: Path, minimum_per_class: int = 0
) -> tuple[list[str], dict[str, int]]:
    if minimum_per_class < 0:
        raise ValueError("Minimum per class cannot be negative.")

    errors: list[str] = []
    counts = {category: 0 for category in CATEGORIES}
    seen_ids: set[str] = set()
    seen_phrases: set[str] = set()

    try:
        with path.open(encoding="utf-8-sig", newline="") as dataset_file:
            reader = csv.DictReader(dataset_file)
            if reader.fieldnames is None:
                return ["CSV is empty or has no header."], counts
            missing = [
                column for column in CSV_COLUMNS if column not in reader.fieldnames
            ]
            if missing:
                return [f"Missing required columns: {', '.join(missing)}."], counts

            for row_number, row in enumerate(reader, start=2):
                identifier = (row.get("ID") or "").strip()
                phrase = (row.get("Phrase") or "").strip()
                category = (row.get("Category") or "").strip()
                if not identifier:
                    errors.append(f"Row {row_number}: ID is empty.")
                elif identifier in seen_ids:
                    errors.append(f"Row {row_number}: duplicate ID {identifier!r}.")
                else:
                    seen_ids.add(identifier)

                if not phrase:
                    errors.append(f"Row {row_number}: Phrase is empty.")
                elif phrase.casefold() in seen_phrases:
                    errors.append(f"Row {row_number}: duplicate phrase.")
                else:
                    seen_phrases.add(phrase.casefold())

                if category not in CATEGORIES:
                    errors.append(
                        f"Row {row_number}: unsupported Category {category!r}."
                    )
                else:
                    counts[category] += 1
    except OSError as error:
        return [f"Could not read {path}: {error}"], counts
    except csv.Error as error:
        return [f"Invalid CSV: {error}"], counts

    for category, count in counts.items():
        if count < minimum_per_class:
            errors.append(
                f"Category {category!r} has {count} rows; {minimum_per_class} required."
            )
    return errors, counts


def feature_balance(path: Path) -> dict[str, object]:
    per_class: dict[str, dict[str, object]] = {
        category: {
            "count": 0,
            "prompted_figure_counts": Counter(),
            "word_count_buckets": Counter(),
            "first_person_count": 0,
            "negation_count": 0,
            "question_count": 0,
            "exclamation_count": 0,
            "unique_tokens": set(),
            "total_tokens": 0,
        }
        for category in CATEGORIES
    }

    with path.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        if reader.fieldnames is None or any(
            column not in reader.fieldnames for column in ("Phrase", "Category")
        ):
            raise ValueError(f"{path} must contain Phrase and Category columns.")
        for row_number, row in enumerate(reader, start=2):
            category = (row.get("Category") or "").strip()
            phrase = (row.get("Phrase") or "").strip()
            if category not in per_class:
                raise ValueError(
                    f"Row {row_number}: unsupported category {category!r}."
                )
            if not phrase:
                raise ValueError(f"Row {row_number}: Phrase is empty.")

            stats = per_class[category]
            tokens = [token.casefold() for token in _TOKEN.findall(phrase)]
            word_count = len(tokens)
            bucket = "1-8" if word_count <= 8 else "9-15" if word_count <= 15 else "16+"
            stats["count"] += 1
            stats["word_count_buckets"][bucket] += 1
            stats["first_person_count"] += bool(_FIRST_PERSON.intersection(tokens))
            stats["negation_count"] += bool(_NEGATION.intersection(tokens))
            stats["question_count"] += "?" in phrase
            stats["exclamation_count"] += "!" in phrase
            stats["unique_tokens"].update(tokens)
            stats["total_tokens"] += word_count
            prompted_figure = _PROMPTED_FIGURE.search(row.get("Notes") or "")
            if prompted_figure:
                stats["prompted_figure_counts"][prompted_figure.group(1).strip()] += 1

    result: dict[str, object] = {}
    for category, stats in per_class.items():
        token_count = stats.pop("total_tokens")
        unique_tokens = stats.pop("unique_tokens")
        result[category] = {
            **stats,
            "prompted_figure_counts": dict(stats["prompted_figure_counts"]),
            "word_count_buckets": dict(stats["word_count_buckets"]),
            "first_person_rate": (
                stats["first_person_count"] / stats["count"] if stats["count"] else 0.0
            ),
            "negation_rate": (
                stats["negation_count"] / stats["count"] if stats["count"] else 0.0
            ),
            "question_rate": (
                stats["question_count"] / stats["count"] if stats["count"] else 0.0
            ),
            "exclamation_rate": (
                stats["exclamation_count"] / stats["count"] if stats["count"] else 0.0
            ),
            "lexical_diversity": (
                len(unique_tokens) / token_count if token_count else 0.0
            ),
        }
    return result


def append_sentences(
    path: Path,
    category: str,
    sentences: list[str],
    notes: str = "",
) -> None:
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")
    if not sentences or any(not sentence.strip() for sentence in sentences):
        raise ValueError("Sentences must be a non-empty list of non-empty strings.")

    path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[int] = set()
    has_data = path.exists() and path.stat().st_size > 0
    if has_data:
        with path.open(encoding="utf-8-sig", newline="") as dataset_file:
            reader = csv.DictReader(dataset_file)
            if reader.fieldnames is None or any(
                column not in reader.fieldnames for column in CSV_COLUMNS
            ):
                raise ValueError(f"{path} does not have the required CSV columns.")
            for row in reader:
                try:
                    existing_ids.add(int(row["ID"]))
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path} contains a non-integer ID.") from error

    next_id = max(existing_ids, default=0) + 1
    with path.open("a", encoding="utf-8", newline="") as dataset_file:
        writer = csv.DictWriter(dataset_file, fieldnames=CSV_COLUMNS)
        if not has_data:
            writer.writeheader()
        for offset, sentence in enumerate(sentences):
            writer.writerow(
                {
                    "ID": next_id + offset,
                    "Phrase": sentence.strip(),
                    "Category": category,
                    "Notes": notes,
                }
            )
