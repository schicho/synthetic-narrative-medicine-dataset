# Synthetic Narrative Medicine Dataset

A cross-platform Python project for generating and evaluating a synthetic
dataset of narrative-medicine sentences. It uses [uv](https://docs.astral.sh/uv/)
for project and dependency management and can connect to a local [LM Studio](https://lmstudio.ai/download)
OpenAI-compatible server on Linux or Windows.

## Getting started

1. Install uv and Python 3.11 or newer.
2. Install and start LM Studio, load a chat/instruct model, and enable its
   local server (the default URL is `http://localhost:1234/v1`).
3. From the project directory, install the project and its development tools:

   ```console
   uv sync
   ```

4. List the available commands:

   ```console
   uv run narrative-medicine --help
   ```

## Generate sentences

Generate a batch for one category. The model name is the identifier shown by
the LM Studio server; it may vary by model and LM Studio configuration.

```console
uv run narrative-medicine generate metaphor 10 --model local-model
uv run narrative-medicine generate other_figures_of_speech 10 --figure-type simile --model local-model
uv run narrative-medicine generate other_figures_of_speech 10 --figure-type hyperbole --model local-model
uv run narrative-medicine generate other_figures_of_speech 10 --figure-type rhetorical-question --model local-model
uv run narrative-medicine generate other_figures_of_speech 10 --figure-type repetition --model local-model
uv run narrative-medicine generate non-rhetorical 10 --model local-model
```

Generation writes to `data/drafts/synthetic_dataset.csv` by default and records
the exact prompt, model ID, settings, and batch ID in a neighbouring `.runs.jsonl`
file. Generated category labels are intended labels, not verified ground truth.
Manually inspect and correct or remove rows directly in the CSV before using
them as reviewed data.

Metaphor prompts randomly select an action-verb, sensory-adjective, or
transformation structure focus for each batch to reduce repeated sentence
patterns; the selected focus is included in each generated row's `Notes` and
in the run manifest. Generation uses temperature 0.9 and frequency penalty
0.2. If the model returns more non-empty lines than requested, the first
requested number are kept and a warning is logged; responses with too few
lines are retried.

```console
uv run narrative-medicine generate metaphor 10 --model local-model \
  --output data/drafts/synthetic_dataset.csv
```

Generate each class and subtype into separate CSV files or append batches to
one file. The CSV keeps the assignment's four-column schema: `ID`, `Phrase`,
`Category`, and `Notes`. Review directly in a spreadsheet or text editor:
check that the phrase fits its assigned class, edit or delete unsuitable rows,
and optionally record a verified figure subtype in `Notes`. The generated
subtype in `Notes` records the prompt used, not an independently verified
annotation. For `other_figures_of_speech`, `--figure-type` is required.
Separate batches support simile, hyperbole, rhetorical question, and
repetition/anaphora; aim for roughly 125 manually accepted examples of each if
targeting 500 examples in the class. Preserve the original outputs or run
manifests if you need an audit trail of edits.

## Validate and evaluate

```console
uv run narrative-medicine validate data/synthetic_dataset.csv
uv run narrative-medicine validate data/synthetic_dataset.csv --minimum-per-class 500
uv run narrative-medicine balance data/synthetic_dataset.csv
uv run narrative-medicine semantic-audit data/synthetic_dataset.csv
uv run narrative-medicine train data/synthetic_dataset.csv --report reports/baseline.json
```

Validation checks the CSV schema, IDs, empty values, allowed category labels,
duplicate phrases, and (optionally) per-class minimum counts. Manually review
and correct the CSV before treating model-assigned labels as ground truth. The
baseline classifier uses a stratified split grouped by generation batch when
run IDs are available, TF-IDF features, and logistic regression. It needs at
least five distinct generation batches per class for this grouped evaluation.
Report the split seed, per-class performance, errors, and whether labels were
manually checked. If batches are missing, rows are treated as separate groups,
so that split cannot measure generalization to unseen prompts or models. This
non-pretrained classifier is only an initial functional test.

`balance` reports class and prompted-subtype counts plus exploratory text
features (length, first-person wording, negation, questions, and lexical
diversity). These simple proxies do not capture every linguistic feature and
need manual interpretation.
`semantic-audit` calls the local LM Studio embeddings endpoint,
compares each sentence with fixed manually written reference sentences, and
exports cosine similarities and PCA coordinates. These are triage and
exploration metrics: they do not verify rhetorical labels and must not replace
human review. Calibrate their interpretation against manually checked
examples before using any threshold. The nearest-reference-category agreement
is not classifier accuracy; it compares to a small fixed set of manually
written anchors.

## Methodological status

The workflow follows the seven recommendations in the local WI-IAT paper:
define a label ontology; compare models; generate iteratively with manual
oversight; use automatic and semantic checks alongside human review; balance
labels and text features; evaluate a downstream classifier; and document
prompts, models, limitations, and provenance. The current model comparison is
only a small exploratory pilot, not a definitive model selection. See
[README.txt](README.txt) for the ontology, pilot results, and remaining work.

## Project and data documentation

See [README.txt](README.txt) for the dataset datasheet template, including the
required title, description, CSV structure, generation method, licence,
author, and completion date.

## Development

```console
uv run pytest
```

The project uses only standard library CSV/JSON facilities and dependencies
listed in `pyproject.toml`; no operating-system-specific paths or commands are
required.
