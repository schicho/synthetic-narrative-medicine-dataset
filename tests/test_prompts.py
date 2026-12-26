import pytest

from narrative_medicine.generation import _parse_sentences
from narrative_medicine.prompts import (
    METAPHOR_STRUCTURE_HINTS,
    build_prompt,
)


def test_build_prompt_rejects_unknown_category():
    with pytest.raises(ValueError, match="Unsupported category"):
        build_prompt("unknown", 1)


def test_metaphor_prompt_requests_concrete_direct_images():
    prompt = build_prompt("metaphor", 3)

    assert "Every sentence must use a metaphor" in prompt
    assert "My heartbeat was a drum" in prompt
    assert "My heartbeat sounded like a drum" in prompt
    assert "My heart was beating quickly" in prompt
    assert "natural, concrete sentences" in prompt


@pytest.mark.parametrize("structure_hint", METAPHOR_STRUCTURE_HINTS)
def test_metaphor_prompt_includes_structure_hint(structure_hint):
    prompt = build_prompt("metaphor", 3, structure_hint=structure_hint)

    assert f"Structure focus for this batch: {structure_hint}" in prompt
    assert "vary sentence openings and grammatical constructions" in prompt


def test_metaphor_prompt_randomly_selects_structure_hint(monkeypatch):
    from narrative_medicine import prompts

    monkeypatch.setattr(
        prompts.random,
        "choice",
        lambda hints: hints[1],
    )

    assert METAPHOR_STRUCTURE_HINTS[1] in build_prompt("metaphor", 3)


def test_other_figures_prompt_distinguishes_similes_from_metaphors():
    prompt = build_prompt("other_figures_of_speech", 3, "simile")

    assert "exactly the requested non-metaphorical figure of speech" in prompt
    assert "My heart beat like a drum while I waited" in prompt
    assert "Keep the rest of the sentence literal" in prompt
    assert "Do not include a direct metaphor" in prompt


def test_non_rhetorical_prompt_requests_patient_voice_and_literal_reports():
    prompt = build_prompt("non-rhetorical", 3)

    assert "plain, natural sentences in a patient's voice" in prompt
    assert "I felt pain in my lower back while sitting" in prompt
    assert "general medical explanations" in prompt
    assert "idioms (such as 'a lump in my throat')" in prompt


@pytest.mark.parametrize(
    ("figure_type", "expected"),
    [
        ("simile", "'like' or 'as ... as'"),
        ("hyperbole", "exaggerate only the count or duration"),
        ("rhetorical-question", "the speaker is not seeking an actual answer"),
        ("repetition", "at the start of at least three clauses"),
    ],
)
def test_each_other_figure_has_a_specific_prompt(figure_type, expected):
    prompt = build_prompt("other_figures_of_speech", 2, figure_type)

    assert expected in prompt


def test_other_figures_requires_an_explicit_device():
    with pytest.raises(ValueError, match="Choose a figure type"):
        build_prompt("other_figures_of_speech", 2)


def test_figure_type_is_only_valid_for_other_figures():
    with pytest.raises(ValueError, match="only be used"):
        build_prompt("metaphor", 2, "simile")
    with pytest.raises(ValueError, match="Unsupported figure type"):
        build_prompt("other_figures_of_speech", 2, "personification")


def test_prompt_requests_exact_count_of_newline_separated_sentences():
    prompt = build_prompt("metaphor", 3)

    assert "exactly 3 sentences, one sentence per line" in prompt
    assert "Do not include numbering, bullets" in prompt


def test_parse_sentences_requires_exact_number_of_lines():
    assert _parse_sentences("The pain was a clamp.", 1) == [
        "The pain was a clamp."
    ]
    with pytest.raises(ValueError, match="exactly 2"):
        _parse_sentences("one", 2)


def test_parse_sentences_strips_numbered_or_bulleted_prefixes():
    assert _parse_sentences(
        "1. The pain was a clamp.\n- The ache was a tight band.", 2
    ) == [
        "The pain was a clamp.",
        "The ache was a tight band.",
    ]


def test_parse_sentences_trims_excess_lines_with_warning(caplog):
    sentences = _parse_sentences(
        "One sentence.\nTwo sentences.\nThree sentences.",
        2,
    )

    assert sentences == ["One sentence.", "Two sentences."]
    assert "using the first 2" in caplog.text


def test_generate_sentences_retries_wrong_count_without_json_mode(monkeypatch):
    from types import SimpleNamespace

    from narrative_medicine import generation

    outputs = iter(
        ["one sentence", "The pain was a clamp.\nThe ache was a tight band."]
    )
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=next(outputs))
                    )
                ]
            )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=FakeCompletions()
            )

    monkeypatch.setattr(generation, "OpenAI", FakeClient)

    assert generation.generate_sentences(
        "metaphor", 2, "local-model", "http://localhost:1234/v1", "key"
    ) == ["The pain was a clamp.", "The ache was a tight band."]
    assert len(calls) == 2
    assert "response_format" not in calls[0]
    assert calls[0]["temperature"] == 0.9
    assert calls[0]["frequency_penalty"] == 0.2


def test_generate_sentences_trims_extra_lines_without_retry(monkeypatch):
    from types import SimpleNamespace

    from narrative_medicine import generation

    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="First.\nSecond.\nThird."
                        )
                    )
                ]
            )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(generation, "OpenAI", FakeClient)

    assert generation.generate_sentences(
        "non-rhetorical",
        2,
        "local-model",
        "http://localhost:1234/v1",
        "key",
    ) == ["First.", "Second."]
    assert len(calls) == 1


def test_generate_other_figures_requires_device_before_api_call():
    from narrative_medicine.generation import generate_sentences

    with pytest.raises(ValueError, match="Choose --figure-type"):
        generate_sentences(
            "other_figures_of_speech",
            2,
            "local-model",
            "http://localhost:1234/v1",
            "key",
        )
