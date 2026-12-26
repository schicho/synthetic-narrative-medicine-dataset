import logging
import re

from openai import OpenAI

from narrative_medicine.dataset import CATEGORIES
from narrative_medicine.prompts import (
    OTHER_FIGURE_TYPES,
    build_prompt,
    choose_structure_hint,
)

logger = logging.getLogger(__name__)

TEMPERATURE = 0.9
FREQUENCY_PENALTY = 0.2


def _parse_sentences(content: str, expected_count: int) -> list[str]:
    sentences = [
        re.sub(r"^(?:[-*]\s+|\d+[.)]\s*)", "", line).strip()
        for line in content.lstrip("\ufeff").splitlines()
        if line.strip()
    ]
    if len(sentences) < expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} non-empty sentence lines; "
            f"received {len(sentences)}."
        )
    if len(sentences) > expected_count:
        logger.warning(
            "Model returned %s non-empty sentence lines for a request of %s; "
            "using the first %s.",
            len(sentences),
            expected_count,
            expected_count,
        )
    return sentences[:expected_count]


def generate_sentences(
    category: str,
    count: int,
    model: str,
    base_url: str,
    api_key: str,
    figure_type: str | None = None,
    structure_hint: str | None = None,
) -> list[str]:
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")
    if count < 1:
        raise ValueError("Count must be at least 1.")
    if not model.strip():
        raise ValueError("Model name cannot be empty.")
    if category == "other_figures_of_speech" and figure_type is None:
        raise ValueError(
            "Choose --figure-type for other_figures_of_speech: "
            + ", ".join(OTHER_FIGURE_TYPES)
        )
    if category != "other_figures_of_speech" and figure_type is not None:
        raise ValueError(
            "--figure-type can only be used with other_figures_of_speech."
        )
    if category == "metaphor" and structure_hint is None:
        structure_hint = choose_structure_hint(category)
    prompt = build_prompt(category, count, figure_type, structure_hint)

    client = OpenAI(base_url=base_url, api_key=api_key)
    messages = [
        {
            "role": "system",
            "content": (
                "You generate synthetic narrative-medicine text for a "
                "research dataset. Follow category constraints exactly. "
                "Return only the requested sentences, one per line."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    for attempt in range(2):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=TEMPERATURE,
            frequency_penalty=FREQUENCY_PENALTY,
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("Model returned an empty response.")
        try:
            return _parse_sentences(content, count)
        except ValueError:
            if attempt == 1:
                raise
        messages.extend(
            [
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        f"Regenerate the response as exactly {count} "
                        "non-empty sentences, one sentence per line, with "
                        "no numbering, bullets, or other text."
                    ),
                },
            ]
        )
    raise AssertionError("Generation loop completed without a result.")
