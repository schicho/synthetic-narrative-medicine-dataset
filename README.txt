DATASET TITLE
Synthetic dataset for the classification of rhetorical figures in narrative
medicine.

DESCRIPTION
This dataset contains synthetic sentences in a narrative-medicine context.
Each sentence is assigned one of three labels: metaphor, another figure of
speech that does not include a metaphor, or simple and direct (non-rhetorical)
language. It is intended for experiments in classifying rhetorical language,
not for clinical use. The sentences are generated examples, not patient
testimony, and their labels should be checked by a person before use.

DATASET FILES AND STATUS
Final dataset file(s): TO BE COMPLETED
Number of examples in each class: TO BE COMPLETED
Human-review status: TO BE COMPLETED

Example: "The release contains one CSV file with 500 reviewed sentences in
each of the three classes."
Replace this example with the actual file names, counts, and review status.

LABELS
- metaphor: An implicit comparison that describes one thing in terms of
  another. Example: "Anxiety knotted my stomach."
- other_figures_of_speech: A rhetorical device other than metaphor. Example:
  "My heart beat like a drum." (simile)
- non-rhetorical: A literal, direct description without a rhetorical device.
  Example: "I felt pain in my chest."

Use these exact values in the Category column. A phrase that uses "like" or
"as" to make an explicit comparison is a simile, not a metaphor.

DATASET STRUCTURE
The dataset is a UTF-8 CSV file with a header row:
- ID: Unique identifier for the sentence.
- Phrase: The sentence.
- Category: One of the three labels listed above.
- Notes: Optional comments, review notes, or generation provenance.

Example row:
12,"My heart beat like a drum.",other_figures_of_speech,Simile

GENERATION AND REVIEW
TO BE COMPLETED: Document the model(s) used, the model selected and why,
prompt(s), generation settings, and date or period of generation. Summarize
how generated sentences were reviewed and corrected, how class and language
variation were checked, and what validation was performed. Include the
classifier tested and the evaluation method and results, if completed.

Example summary: "We compared [model A] and [model B] using the same prompts.
We selected [model] because [reason]. We generated sentences in batches using
the prompts below, then [describe who reviewed them and what was corrected].
We checked [describe class counts, duplicates, language variation, or other
validation]. The classifier achieved [result] on [evaluation split]."
Replace all bracketed text with what was actually done; do not report planned
checks as completed.

Example prompts (adapt and record the exact prompts used):
- Metaphor: "Write short narrative-medicine sentences describing a patient's
  bodily sensations with a metaphor. Do not use similes."
- Other figure of speech: "Write short narrative-medicine sentences using a
  simile, without using a metaphor."
- Non-rhetorical: "Write short, literal narrative-medicine sentences about a
  patient's experience, without rhetorical devices."

These are examples, not a record of the exact prompts used. Preserve the
actual prompt text and generation settings with the project records so the
dataset can be reproduced.

LIMITATIONS AND RESPONSIBLE USE
Synthetic sentences may be unnatural, repetitive, stereotyped, or assigned
the wrong label. Human review and classifier results do not establish
clinical validity or representativeness. Do not use this dataset for
diagnosis, treatment, or other clinical decisions.

LICENCE
Creative Commons BY-NC-SA 2.5 Italy:
https://creativecommons.org/licenses/by-nc-sa/2.5/it/

AUTHOR
TO BE COMPLETED: Student name(s)

DATE OF CREATION
TO BE COMPLETED: Date the final dataset was completed (YYYY-MM-DD)

REFERENCE
Franzoni, Valentina. "Towards Responsible Generation of Synthetic Datasets
with Large Language Models." 2025 IEEE/WIC International Conference on Web
Intelligence and Intelligent Agent Technology (WI-IAT), 2025.
https://doi.org/10.1109/WI-IAT67162.2025.00123
