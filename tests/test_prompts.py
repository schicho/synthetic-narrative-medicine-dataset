import pytest

from narrative_medicine.generation import _parse_sentences
from narrative_medicine.prompts import (
    build_prompt,
    choose_modifier,
    get_modifiers,
)

METAPHOR_MODIFIERS = get_modifiers("metaphor")
OTHER_FIGURE_MODIFIERS = get_modifiers("other_figures_of_speech")
NON_RHETORICAL_MODIFIERS = get_modifiers("non-rhetorical")


def test_build_prompt_rejects_unknown_category():
    with pytest.raises(ValueError, match="Unsupported category"):
        build_prompt("unknown", 1)


def test_metaphor_prompt_requests_concrete_direct_images():
    prompt = build_prompt("metaphor", 3)

    assert "Every sentence must express a sensation through a direct metaphor" in prompt
    assert "My heartbeat was a drum" in prompt
    assert "My heartbeat sounded like a drum" in prompt
    assert "My heart was beating quickly" in prompt
    assert "natural, concrete short sentences" in prompt


@pytest.mark.parametrize("modifier", METAPHOR_MODIFIERS)
def test_metaphor_prompt_includes_modifier(modifier):
    prompt = build_prompt("metaphor", 3, modifier)

    assert f"Modifier for this batch: {modifier.instruction}" in prompt


@pytest.mark.parametrize(
    "category",
    ("metaphor", "other_figures_of_speech", "non-rhetorical"),
)
def test_modifier_is_randomly_selected_for_each_category(category, monkeypatch):
    from narrative_medicine import prompts

    expected_modifier = get_modifiers(category)[1]
    monkeypatch.setattr(
        prompts.random,
        "choice",
        lambda modifiers: modifiers[1],
    )

    assert choose_modifier(category) == expected_modifier
    assert expected_modifier.instruction in build_prompt(category, 3)


@pytest.mark.parametrize("modifier", NON_RHETORICAL_MODIFIERS)
def test_non_rhetorical_prompt_includes_plain_language_modifier(modifier):
    prompt = build_prompt("non-rhetorical", 3, modifier)

    assert f"Modifier for this batch: {modifier.instruction}" in prompt


def test_other_figures_prompt_distinguishes_similes_from_metaphors():
    simile = next(m for m in OTHER_FIGURE_MODIFIERS if m.name == "simile")
    prompt = build_prompt("other_figures_of_speech", 3, simile)

    assert "Each sentence must clearly use only the rhetorical device specified" in prompt
    assert "If the requested device is a simile, make its comparison clear" in prompt
    assert "do not use a simile-style comparison" in prompt
    assert "My stiff knee moved like a rusted hinge" in prompt
    assert "My knee locked into iron" in prompt


def test_non_rhetorical_prompt_requests_patient_voice_and_literal_reports():
    prompt = build_prompt("non-rhetorical", 3)

    assert "natural, concrete short sentences in a patient's voice" in prompt
    assert "My left wrist swelled slightly after I lifted the box" in prompt
    assert "not a general medical explanation" in prompt
    assert "do not turn a sensation into an unrelated object" in prompt
    assert '"the way"' in prompt


@pytest.mark.parametrize("modifier", OTHER_FIGURE_MODIFIERS)
def test_each_other_figure_modifier_has_examples_and_device_boundaries(modifier):
    prompt = build_prompt("other_figures_of_speech", 2, modifier)

    assert prompt.count("GOOD:") == 3
    assert 1 <= prompt.count("NOT THIS DEVICE:") <= 2


def test_non_comparison_figure_prompt_separates_device_families():
    hyperbole = next(m for m in OTHER_FIGURE_MODIFIERS if m.name == "hyperbole")
    prompt = build_prompt("other_figures_of_speech", 3, hyperbole)

    assert "For any other requested device, do not use a simile-style comparison" in prompt
    assert "Across the batch, vary subjects, verbs, sentence openings, and clause shapes" in prompt
    assert "antithesis, asyndeton, polysyndeton" not in prompt


def test_non_rhetorical_modifiers_focus_on_style_not_fixed_scenes():
    modifier_names = {modifier.name for modifier in NON_RHETORICAL_MODIFIERS}

    assert modifier_names == {
        "body-part-opening",
        "care-interaction",
        "concise-observation",
        "measurable-detail",
        "past-tense",
        "physical-trigger",
        "present-tense",
        "symptom-change",
        "time-opening",
    }


def test_modifier_must_belong_to_requested_category():
    with pytest.raises(ValueError, match="Unsupported modifier"):
        build_prompt("metaphor", 2, OTHER_FIGURE_MODIFIERS[0])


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
