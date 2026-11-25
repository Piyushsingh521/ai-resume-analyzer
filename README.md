# AI Resume Analyzer & Interview Coach

A college project using local scikit-learn models, OCR and template-based
coaching. No external AI/LLM APIs are used.

## Current status

Phases 1–8 provide local model training, resume analysis, resume exports,
interview practice, study plans, and a Streamlit interface. Follow the phase order
in `CODEX_INSTRUCTIONS.md`; its numbering supersedes the older plan numbering.

Defaults: English, Streamlit, SQLite, offline Vosk and PDF/DOCX export.

## Setup

Python 3.10-3.12 is recommended for the combined ML and speech dependency set.
The current host has Python 3.13; installing all application packages there has
not been verified. Setup downloads packages from their normal package sources;
the eventual application will process data locally.

Windows PowerShell:

```powershell
./setup.ps1
# Validate an already-installed environment:
python scripts/validate_foundation.py
```

Linux/macOS: `bash setup.sh`.

Setup creates `.venv` and installs requirements. It does not invoke training
scripts or launch a UI before those components exist.

Before OCR and speech phases, install Tesseract and Poppler locally, and obtain
the `en_core_web_sm` spaCy model, the required NLTK corpora and the
`vosk-model-small-en-us-0.15` offline model. Paths can be configured in
`config/config.yaml`. These model assets are not bundled or downloaded by setup.

## Seed data

Run `python scripts/seed_data.py` to regenerate the seed files. This **replaces**
the generated datasets; preserve any manual additions first. It needs only the
Python standard library and uses no network or real candidate information.

- `skills_database.json`: categorized starter taxonomy (`technical`, `soft`, `tools`).
- `action_verbs.json`: lowercase list used by scoring and rewriting.
- `ats_keywords.json`: keyword lists grouped by industry.
- `resume_sections.csv`: 540 synthetic examples, 60 per section label.
- `common_questions.json`: 204 records grouped by interview category, with tips
  and difficulty; technical records also identify a skill.
- `answer_templates.json`: STAR and technical answer structures.

The skills inventory is intentionally a starter set, below the proposed 2,000+
entries. Expand it with reviewed skills rather than padding with duplicates.
These lists are aids, not an exhaustive measure of candidate ability.

Section examples derive from six template families per label, each with ten
domain variants. For meaningful Phase 2 evaluation, hold out entire template
families (family index = row-within-label // 10), and add independently written
examples. A random row split would overstate generalization. Synthetic ATS
training labels will represent a scoring heuristic, not a real employer's ATS.

## Train the models

```powershell
python models/training/train_section_classifier.py
python models/training/train_ats_model.py
```

Both scripts save artifacts under `models/trained/`. The classifier accepts
raw text through its fitted pipeline. The ATS regressor accepts eight values
in the order specified by `ats.feature_names`, each scaled from 0 to 1.
Retrain the artifacts in your environment after changing scikit-learn versions.

## Verify extraction and matching

Run `python -m scripts.verify_phase3` from the project root. It generates
sample documents and checks parsing, skills, and similarity. Add `--strict`
to require every document and NER check. For scanned documents, make Tesseract
and Poppler available on PATH or configure their paths in the YAML file.
Install the local spaCy English model for person-name extraction.

For Windows image OCR without a separate Tesseract executable, use the
Tesseract-backed Python wheel. Run these commands from the project root
using the same Python version that runs Streamlit:

```powershell
python -m pip install --only-binary=:all: --target .venv/ocr tesserocr
New-Item -ItemType Directory -Force .venv/ocr/tessdata | Out-Null
Invoke-WebRequest https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -OutFile .venv/ocr/tessdata/eng.traineddata
```

The app uses the downloaded language data locally when extracting text.
Scanned PDF input also requires pdfplumber, pdf2image, and Poppler.

Run `python -m scripts.verify_phase45 --strict` to check scoring, gaps,
rewrite behavior, both exports, and daily schedules. The resume builder's
`build()` returns the revised resume and `export()` writes it to
`output/perfect_resume.pdf` and `output/perfect_resume.docx` by default.
Pass a Unicode TTF via `font_path` when your resume requires characters
outside the PDF's default font encoding.

## Run the app

After setup and model training, run `python -m streamlit run app.py` from
the project root and open `http://127.0.0.1:8501`. You can paste resume text
directly or extract it from a supported upload. Voice practice requires the
local Vosk model and a browser microphone. Audio feedback requires a working
pyttsx3 speech driver. Text practice and feedback work independently.

Run `python -m pytest -q` for unit tests and
`python -m scripts.verify_streamlit` for the eight-page walkthrough. The
walkthrough requires both export libraries and the two trained models.
