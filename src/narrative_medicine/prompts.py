import random
from dataclasses import dataclass
from pathlib import Path

from narrative_medicine.dataset import CATEGORIES

_PROMPT_ROOT = Path(__file__).with_name("prompts")


@dataclass(frozen=True)
class PromptModifier:
    name: str
    instruction: str


def _read_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def get_modifiers(category: str) -> tuple[PromptModifier, ...]:
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")

    modifier_dir = _PROMPT_ROOT / category / "modifiers"
    if not modifier_dir.is_dir():
        raise FileNotFoundError(f"Prompt modifier directory not found: {modifier_dir}")
    modifiers = tuple(
        PromptModifier(path.stem, _read_prompt(path))
        for path in sorted(modifier_dir.glob("*.md"))
    )
    if not modifiers:
        raise ValueError(f"No prompt modifiers found for category: {category}")
    return modifiers


def choose_modifier(category: str) -> PromptModifier:
    return random.choice(get_modifiers(category))


def build_prompt(
    category: str,
    count: int,
    modifier: PromptModifier | None = None,
) -> str:
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")
    if count < 1:
        raise ValueError("Count must be at least 1.")

    modifiers = get_modifiers(category)
    if modifier is not None and modifier not in modifiers:
        raise ValueError("Unsupported modifier for the requested category.")
    if modifier is None:
        modifier = random.choice(modifiers)

    parts = [
        f"Generate exactly {count} distinct short sentences for narrative medicine.",
        _read_prompt(_PROMPT_ROOT / category / "base.md"),
    ]
    if modifier:
        parts.append(f"Modifier for this batch: {modifier.instruction}")
    parts.append(
        "Do not include real patient details, or medical advice. Make the "
        "sentences distinct without changing the required category. "
        f"Return exactly {count} sentences, one sentence per line. Do not "
        "include numbering, bullets, quotation marks, blank lines, headings, "
        "explanations, or any other text."
    )
    return " ".join(parts)
