Dataset Title: Synthetic dataset for the classification of rhetorical figures in narrative medicine.

Description:
This dataset contains synthetic sentences written in a narrative-medicine
context. Each sentence is assigned one of three intended rhetorical labels:
metaphor, another figure of speech that does not include a metaphor, or
non-rhetorical direct language. It is intended for research and educational
experiments in text classification. All generated sentences require human
review; model-assigned categories are not ground truth until reviewed.

Dataset structure:
The dataset is stored as UTF-8 CSV with a header and these columns:
- ID: unique integer identifier for a sentence.
- Phrase: the generated sentence, reviewed and corrected by project members.
- Category: one of metaphor, other_figures_of_speech, or non-rhetorical.
- Notes: optional comments or context. Generated records include run and model
  provenance and a prompted figure subtype when applicable. Prompted subtype
  is provenance, not a verified label; record manual corrections or verified
  subtypes here if useful.

Scope and label ontology:
- metaphor: a direct non-literal identification of one thing with another
  ("My heartbeat was a drum"). A simile using "like" or "as ... as" is not
  labelled metaphor.
- other_figures_of_speech: a non-metaphorical rhetorical device. The initial
  controlled subtypes are simile, hyperbole, rhetorical question, and
  repetition/anaphora. Personification is excluded from the initial taxonomy
  because it is often metaphorical and can blur the no-metaphor boundary.
- non-rhetorical: a literal, direct patient or care statement without a
  rhetorical device.
The project brief's "heart ... like a drum" sentence is a simile and belongs
to other_figures_of_speech. The subtype is recorded in Notes to permit
subtype-level balancing while preserving the requested three Category labels.

Generation method:
Sentences can be generated with a locally running model through the
OpenAI-compatible API served by LM Studio. Start the model server in LM Studio,
then use the `narrative-medicine generate` command documented in README.md.
The default endpoint is http://localhost:1234/v1. Record the exact model name,
model version/file, quantization, LM Studio version, generation date, and
relevant settings in the project records before creating the final dataset.
Generation writes to a CSV and a JSON Lines run manifest next to the CSV with
the exact prompt, model ID, category/subtype, timestamp, temperature, and
output path. Generated labels are intended labels, not verified ground truth;
manually inspect and correct the CSV before using it as reviewed data.

Prompt templates used by the command:
- Metaphor: Generate {count} distinct short sentences for narrative medicine.
  Each must contain a clear metaphor about a patient's bodily sensations.
  A metaphor describes one thing as another ("My heartbeat was a drum"); a
  simile explicitly compares using "like" ("My heartbeat sounded like a drum")
  and does not belong in this class. Plain literal reports are not metaphors
  either. Ask for short, natural sentences grounded in familiar patient
  experiences. Avoid real patient details, diagnoses, and medical advice.
- Other figures: Generate {count} distinct short, natural sentences about
  bodily sensations or care, using exactly one selected device per generation
  batch: simile, hyperbole, rhetorical question, or repetition/anaphora. Use
  the `--figure-type` option to select it. Separate prompts support better
  subtype coverage than asking one prompt to mix devices; the selected type is
  recorded in Notes as prompt provenance, not as a verified annotation.
  The prompts require an explicit simile marker, an obvious subjective
  exaggeration for hyperbole, a question mark for rhetorical questions, and
  repeated clause openings for anaphora. Review every sentence for label fit.
  If targeting 500 examples in the other-figures class, aim for about 125
  reviewed examples of each subtype.
- Non-rhetorical: Generate {count} distinct short, plain sentences in a
  patient's voice, reporting a specific bodily sensation or moment of care
  literally (for example, "I felt pain in my lower back while sitting"). Do
  not use comparisons, metaphors, idioms, exaggeration, or poetic language
  (for example, "a lump in my throat"); avoid general medical explanations.

The request asks the model to return one sentence per line. The program checks
the number of returned lines and appends them to a draft CSV, but does not
claim that the intended category has been validated. Generate manageable
batches, inspect and edit every output, and retain model/prompt manifests.

Responsible-generation procedure:
1. Define the scope and label boundaries above before generation. The paper
   recommends an explicit ontology; this project uses a three-class rhetorical
   ontology with four controlled subtypes under the non-metaphor class.
2. Compare candidate local models on the same prompt, batch size, and settings.
   Record model IDs and settings; select based on human-assessed label fit,
   naturalness, diversity, and absence of bias, not on one output alone.
3. Generate in small batches. Manually inspect every output in the CSV; edit
   or remove sentences that do not fit their assigned label. For other
   figures, verify the actual rhetorical device rather than relying on the
   prompted subtype in Notes. Keep the generated CSV and run manifest so
   changes can be traced to their prompts.
4. Use `validate` for schema, IDs, duplicate phrases, and class counts. Use
   `semantic-audit` for anchor-based cosine similarities and a PCA projection,
   and `balance` for lexical and structural feature summaries.
   These automated measures are exploratory only; they do not prove a label.
5. Balance to at least 500 manually checked examples per top-level class. For the
   500-example non-metaphor class, target about 125 examples for each of the
   four rhetorical subtypes. Inspect sentence-length, first-person,
   negation, and question distributions as prompts are iterated. These
   automatically reported text features are simple proxies, not full linguistic
   analyses.
6. Train the classifier on manually checked examples when available. For an
   explicitly exploratory run, generated labels can be used before manual
   review, but report that limitation. When generation batch IDs exist, hold
   out entire batches so near-duplicate prompt/model outputs cannot leak
   between train and test.
   Report it as a downstream functional test, not as proof of realism or
   clinical validity. The current TF-IDF/logistic-regression implementation is
   a non-pretrained baseline; a pretrained reference classifier remains future
   work.
7. Preserve generation manifests, manual changes, model details, prompt
   templates, metrics, balancing strategy, intended uses, and limitations.

Exploratory local model comparison (26 December 2026):
The same prompts and temperature (0.4) were tried through LM Studio with
meta-llama-3.1-8b-instruct, llama-3.2-3b-instruct, and google/gemma-4-e4b.
Each model generated 6 metaphor, 4 simile, and 4 non-rhetorical examples
(14 outputs per model).
LM Studio's local model endpoint reports Q4_K_S quantization for both Llama
models and Q4_K_M for Gemma 4. The LM Studio application version was not
available from the API and was not recorded.
Manual pilot label-fit observations:
- Llama 3.1: 6/6 metaphors used direct metaphoric wording; 4/4 similes used
  an explicit comparison; 4/4 literal examples were direct patient/care
  statements.
- Llama 3.2: 5/6 metaphors were direct metaphors (one was a simile); 3/4
  similes clearly used a simile; 4/4 literal examples were direct.
- Gemma 4: 6/6 metaphors were identifiable, though often more elaborate; 2/4
  simile prompts returned similes and the other two were literal; 4/4 literal
  examples were direct.
These are small, unblinded samples manually assessed during prompt
development, not a formal or independent evaluation. They suggest
meta-llama-3.1-8b-instruct as a provisional candidate for the next pilot, not
as a final selected model. Quantization was subsequently recovered from the
local model API, but exact model file and LM Studio application version were
not captured during these calls and must be recorded in a formal
model-selection experiment.

Current data status:
A small exploratory pilot is stored under `data/samples/pilot/`: 20 generated
sentences per class, collected in five batches per class. Two exact duplicate
phrases were removed from `classifier_input.csv`; the original class CSVs and
`combined.csv` retain the generated rows. Obsolete automated-review status
text was removed from their Notes fields. None of these pilot rows has been
manually checked, so the pilot is not a final dataset and its labels are not
verified. It does not meet the assignment's minimum count.
The example "The patient's heart was beating like a drum during a march" is a
simile, so under this project's label definitions it belongs to
other_figures_of_speech, not metaphor. It illustrates the desired concrete,
everyday style, not the metaphor label.

Manual validation and evaluation procedure:
1. Define the scope and label ontology; use the three categories above
   consistently, with metaphors excluded from other_figures_of_speech.
2. Compare candidate models and prompt variations for label fit, coherence,
   diversity, and unwanted stereotypical or misleading depictions. Record the
   selection rationale and generation settings.
3. Open each generated CSV in a spreadsheet or text editor. Check every
   sentence against its assigned category, correct or remove unsuitable
   examples, and verify prompted subtypes rather than trusting them as labels.
   Record corrections in Notes if useful; preserve the original generated CSV
   and run manifest when an audit trail is needed.
4. Balance to at least 500 manually checked examples per class. Also inspect
   variation across syntax, sentence length, register, and narrative context;
   equal class counts alone do not guarantee a balanced dataset.
5. Run the project's CSV validation and baseline classifier. Report whether the
   labels were manually checked, the split, random seed, per-class performance,
   and limitations. The baseline classifier is not a substitute for manual
   validation.
6. Preserve prompt versions, model details, manual changes, and the final
   dataset version to enable replication.

Limitations and responsible use:
These are model-generated examples, not authentic patient testimony or
clinical evidence. Synthetic text can encode stereotypes, omit real-world
variation, or receive an incorrect rhetorical label. Do not include personal
health information in prompts. Do not use this dataset for clinical decisions
or to make claims about patients without appropriate validation.

Licence:
Creative Commons Attribution-NonCommercial-ShareAlike 2.5 Italy
(CC BY-NC-SA 2.5 Italy): https://creativecommons.org/licenses/by-nc-sa/2.5/it/

Author:
Student name(s): TO BE COMPLETED

Date of creation:
Date the project was completed: TO BE COMPLETED

Methodological reference:
Franzoni, Valentina. "Towards Responsible Generation of Synthetic Datasets
with Large Language Models." 2025 IEEE/WIC International Conference on Web
Intelligence and Intelligent Agent Technology (WI-IAT), 2025.
https://doi.org/10.1109/WI-IAT67162.2025.00123
