import random
from textwrap import dedent

from narrative_medicine.dataset import CATEGORIES

OTHER_FIGURE_TYPES = (
    "simile",
    "hyperbole",
    "rhetorical-question",
    "repetition",
)

METAPHOR_STRUCTURE_HINTS = (
    "Favor action-verb metaphors, where the verb carries the image.",
    "Favor sensory-adjective metaphors that make a bodily sensation tangible.",
    "Favor transformation metaphors using constructions such as 'became' or 'turned into'.",
    "Use a transitive verb where the sensation or emotion acts like a physical object (e.g., 'Anxiety knotted my stomach.').",
    "Make the body part itself transform into another material or state (e.g., 'My calves hardened into iron.').",
    "Describe the sensation as an object occupying or lining a body part (e.g., 'Sandpaper lined my throat.').",
    "Place a weather, sound, or spatial phenomenon inside the body without using 'was/is' (e.g., 'Fog pooled behind my eyes.').",
    "Convey the metaphor through material adjectives rather than nouns (e.g., 'A tinny, frayed ache pulled at my jaw.').",
    "Frame the sensation by how it moves or travels (e.g., 'Dizziness spiraled down my spine.').",
    "Imply a physical tool or force acting on the body without naming it as a copula (e.g., 'Every cough sawed at my sternum.').",
)

_CATEGORY_INSTRUCTIONS = {
    "metaphor": dedent(
        """\
        Write natural, concrete sentences about a patient's own bodily sensations (such as pain, heartbeat, breathing, nausea, fatigue, fever, or dizziness).
        Every sentence must use a metaphor: describe the sensation directly through imagery from another physical domain.

        Avoid the "X was a Y" or "X is a Y" formula completely. Do NOT use "like" or "as" (those are similes).

        Use a variety of grammatical structures across your sentences:
        - Action verbs: 'Anxiety knotted my stomach.' / 'A sharp ache chewed through my knee.'
        - Sensory adjectives: 'My breath came out ragged and paper-thin.' / 'I felt a bruised, heavy silence in my chest.'
        - Physical actions/states: 'My legs turned to wet concrete on the stairs.' / 'The fever pressed a hot palm against my forehead.'
        - Embedded nouns/possessives: 'A low static hummed behind my eyes.' / 'My lungs fought to pull air through a straw.'

        NOT THIS CLASS:
        - 'My heartbeat was a drum in my chest.' (cliché "was a" structure)
        - 'My heartbeat sounded like a drum.' (simile)
        - 'My heart was beating quickly.' (literal)

        Keep to familiar physical experiences; don't make the sentence about the hospital, treatment, diagnosis, or an abstract life journey."""
    ).strip(),
    "other_figures_of_speech": dedent(
        """\
        Write natural, concrete sentences about a patient's bodily sensations or care experience.
        Use exactly the requested non-metaphorical figure of speech.
        Do not include a direct metaphor, a second figure of speech, or figurative wording outside the target device."""
    ).strip(),
    "non-rhetorical": dedent(
        """\
        Write plain, natural sentences in a patient's voice, reporting a specific bodily sensation or moment of care literally.
        GOOD: 'I felt pain in my lower back while sitting.'
        GOOD: 'The nurse asked me to describe when the pain started.'
        NOT THIS CLASS: general medical explanations such as 'A patient's treatment plan may change over time.'
        Do not use comparisons, metaphors, idioms (such as 'a lump in my throat'), exaggeration, or poetic language."""
    ).strip(),
}

_OTHER_FIGURE_INSTRUCTIONS = {
    "simile": dedent(
        """\
        Use one clear simile comparing a patient's bodily sensation or care experience to something familiar, with 'like' or 'as ... as'.
        GOOD: 'My heart beat like a drum while I waited.'
        Keep the rest of the sentence literal; do not add a metaphor or personification."""
    ).strip(),
    "hyperbole": dedent(
        """\
        Every sentence must use hyperbole by exaggerating a patient's subjective experience with an impossibly large number or duration.
        Use a plain statement about waiting, repeating a request, or feeling pain; exaggerate only the count or duration.
        GOOD: 'I asked the nurse a thousand times when she would come back.'
        GOOD: 'I waited a million years for the appointment to start.'
        NOT THIS DEVICE: 'I waited like a statue' (simile), 'The wait was a prison' (metaphor), 'I felt a million needles' (metaphor), or 'I waited ten minutes' (literal).
        Do not add imagery or another figure."""
    ).strip(),
    "rhetorical-question": dedent(
        """\
        Every line must be exactly one rhetorical question in a patient's voice, ending with a question mark.
        It should express frustration, weariness, or worry; the speaker is not seeking an actual answer.
        GOOD: 'How many more times do I have to say that it still hurts?'
        GOOD: 'What else can I do but wait?'
        NOT THIS DEVICE: a question asking for a number, test result, diagnosis, or instruction.
        Keep the wording literal; do not add a metaphor, simile, or hyperbole."""
    ).strip(),
    "repetition": dedent(
        """\
        Every sentence must repeat the exact same short phrase at the start of at least three clauses (anaphora) to emphasize a patient's experience.
        Keep each clause literal and natural.
        GOOD: 'I needed answers, I needed reassurance, I needed someone to listen.'
        NOT THIS DEVICE: a sentence with no repeated phrase.
        Do not add metaphors, similes, personification, or hyperbole."""
    ).strip(),
}


def choose_structure_hint(category: str) -> str | None:
    if category == "metaphor":
        return random.choice(METAPHOR_STRUCTURE_HINTS)
    return None


def build_prompt(
    category: str,
    count: int,
    figure_type: str | None = None,
    structure_hint: str | None = None,
) -> str:
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")
    if count < 1:
        raise ValueError("Count must be at least 1.")
    if figure_type is not None:
        if category != "other_figures_of_speech":
            raise ValueError(
                "--figure-type can only be used with other_figures_of_speech."
            )
        if figure_type not in OTHER_FIGURE_TYPES:
            raise ValueError(f"Unsupported figure type: {figure_type}")
    if category == "other_figures_of_speech" and figure_type is None:
        raise ValueError(
            "Choose a figure type so the dataset can track and balance "
            "the non-metaphor devices."
        )
    if structure_hint is not None and (
        category != "metaphor" or structure_hint not in METAPHOR_STRUCTURE_HINTS
    ):
        raise ValueError("Unsupported structure hint for the requested category.")
    if category == "metaphor" and structure_hint is None:
        structure_hint = choose_structure_hint(category)
    structure_instruction = (
        f"Structure focus for this batch: {structure_hint} "
        "Across the batch, vary sentence openings and grammatical "
        "constructions rather than repeating a single frame."
        if structure_hint
        else ""
    )

    return (
        f"Generate exactly {count} distinct short sentences for narrative "
        f"medicine. {_CATEGORY_INSTRUCTIONS[category]} "
        f"{_OTHER_FIGURE_INSTRUCTIONS[figure_type] if figure_type else ''} "
        f"{structure_instruction} "
        "Do not include real "
        "patient details, diagnoses, or medical advice. Make the sentences "
        "distinct without changing the required category. Return exactly "
        f"{count} sentences, one sentence per line. Do not include numbering, "
        "bullets, quotation marks, blank lines, headings, explanations, or "
        "any other text."
    )
