# AI Resume Analyzer — Project Log

> **Purpose:** This file is auto-updated with every significant action taken on the project.
> Give this file to any AI assistant for full project context.

**Project:** AI Resume Analyzer (College Project)
**Created:** 2026-11-24
**Location:** `d:\ai resume project\`
**Stack:** Python, Streamlit, scikit-learn, Tesseract OCR, Vosk, spaCy

---

## Project Overview

A fully local, API-free AI Resume Analyzer that:
1. Uploads resumes (PDF/DOCX/Image) and extracts text via OCR
2. Parses resume into structured data using custom-trained ML models
3. Scores resume against job descriptions (ATS scoring, 0-100)
4. Identifies gaps (missing skills, keywords, sections)
5. Suggests customizations to improve the resume
6. Prepares interview Q&A with text + voice input/output
7. All AI models are trained locally — no Gemini, Claude, or OpenAI APIs

## Architecture

- **Frontend:** Streamlit multi-page app
- **OCR:** Tesseract + pdfplumber + python-docx
- **ML Models (custom-trained):**
  - Section Classifier (TF-IDF + Linear SVM)
  - ATS Scoring Model (Random Forest Regressor)
  - Similarity Engine (TF-IDF + Cosine Similarity)
  - Answer Evaluator (keyword + STAR + confidence scoring)
- **Speech:** Vosk (offline STT) + pyttsx3 (TTS)
- **Database:** SQLite
- **PDF Generation:** FPDF2

## File Structure

```
config/config.yaml
requirements.txt
setup.ps1 / setup.sh
README.md
scripts/seed_data.py
scripts/validate_foundation.py
data/training/{skills_database.json,action_verbs.json,ats_keywords.json,resume_sections.csv}
data/interview/{common_questions.json,answer_templates.json}
models/{training/,trained/}          # Ready for Phase 2
modules/, nlp/, utils/, ui/, tests/  # Directories reserved for later phases
```

---

## Development Log

### User-run fit-ranker experiment

The user-provided console output reports development macro pairwise agreement
of 60.57% and test agreement of 56.18% for the learned ranker. On test,
the rubric scored 52.91% and the forest 53.23%. Test Spearman correlations
were 0.15106, 0.073401 and 0.078834 for the ranker, rubric and forest,
respectively. The ranker improved on both baselines, with limited overall
separation. The console output does not show resume overlap counts.

### Fit ranking experiment and section review

Prepared `output/section_review.csv` with 40 reproducibly sampled IDs,
ten per baseline category. The checklist contains IDs and empty review
fields. For each section mark present, absent, or unclear after looking
up the original by ID. Keep names and contact details out of notes.

Added `python -m scripts.experiment_fit_ranker`. It trains a logistic
classifier using the scorer's eight features and two text similarity
features. It converts class probabilities to an expected ordinal rank
and reports it alongside the rubric and forest. Exact normalized test
job matches are excluded from development. Development validation is
split by job and resume overlap is reported separately. The original
benchmark JSON and production models remain unchanged.

Verified training, validation and comparison on synthetic pairs. The
real experiment still requires execution in a disconnected environment
due to the previously flagged host telemetry. There is no measured
real-world ranking improvement yet.

### Real dataset benchmark results

Verified the user-run aggregate results in `output/benchmark_results.json`.
The Kaggle text benchmark processed all 466 selected resumes without
recorded errors. The sample covers engineering (118), finance (118),
HR (110), and information technology (120). Average detected skills
ranged from 7.40 (HR) to 9.95 (IT). Experience section coverage ranged
from 76.27% to 90.91%, while education ranged from 4.55% to 13.56%.
Email and phone detection ranged from 0% to 1.69% and 10.00% to 15.25%,
respectively. Without reviewed labels, these measure detection rates rather
than extraction accuracy. Section accuracy and PDF/OCR were not evaluated.

The fit benchmark scored all 1,759 pairs (857 No Fit, 444 Potential Fit,
458 Good Fit) without recorded errors.

| Score | No Fit mean | Potential Fit mean | Good Fit mean | Spearman rho | Macro pairwise agreement | Good vs. Potential agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted rubric | 26.3755 | 28.9468 | 28.8313 | 0.073401 | 52.91% | 49.26% |
| Random Forest | 27.4465 | 29.7070 | 29.8376 | 0.078834 | 53.23% | 49.93% |

Both scores have weak separation on this benchmark. Macro agreement was
close to the 50% chance baseline, and neither reliably ranked Good Fit
above Potential Fit. The rubric placed 4.15% of Good Fit pairs above 70,
while the forest placed none there. These are comparisons with dataset
labels rather than employer outcomes. Inspect missed sections on manually
reviewed resumes and use a separate development split for any tuning so
the reported test results remain an independent baseline.

### Real dataset input check

Confirmed local inputs at `data/kaggle/Resume.csv` and `data/test.csv`.
The four default Kaggle categories contain 466 rows before deduplication.
The fit CSV contains 1,759 labeled pairs (857 No Fit, 444 Potential Fit,
458 Good Fit). Automatic approval review blocked the benchmark after
flagging an external Azure telemetry request, including on an attempted
run with Python networking disabled. No verified real-world scores are
reported from these attempts. Use a verified offline execution environment
before processing the datasets again.

### Offline benchmark harness

Added parser/OCR and ATS fit benchmarks. Both read local CSVs and merge their
aggregate results into separate keys in `output/benchmark_results.json`.
Section accuracy requires reviewed section labels. Contact rates describe
detections. Ranking uses Spearman rho and macro pairwise agreement with
half credit for ties.

Offline fixture checks passed. Four synthetic resumes parsed, one blank row
was counted, a valid PDF yielded clean nonempty text, and a deliberately
corrupt PDF was counted as PdfminerException. The one reviewed fixture block
was classified correctly. Both ATS scores ordered one fixture per fit label
correctly (rho 1.0, agreement 1.0). Only the No Fit example landed in its
illustrative score band. One blank input and one unknown fit label were
counted. The two JSON sections survived sequential writes.

Real-world results are pending because neither dataset was available as a
local file in the checked locations. No dataset transfers were performed.
The fixture results do not measure real-world model performance.

### PDF resume cleanup and scoring realism

Expanded heading recognition and reconstructed wrapped experience bullets at
extraction and parsing. Added technical aliases and limited skill and keyword
gaps to recognized competencies. ATS metrics now recognize percentages with
a trailing plus sign, time units, and counts such as students. Interview
relevance combines stemmed Jaccard overlap and prompt coverage with engineering
concept groups. Resume coaching summarizes missing metrics once, and the planner
adds targeted concurrency and microservices exercises.

The synthetic three-role Ada fixture preserved Amazon, UNC, and Fidelity.
It scored 81.50 weighted ATS and 75.74 from the forest. Section completeness
was 95, quantification 100, and action verbs 75. Distributed systems remained
the requirement gap in the sample JD.

Ten unit tests passed. Ran foundation, Phase 3, Phase 4/5, Ada export, and
Streamlit verification scripts. Digital PDF, scanned PDF, images, DOCX,
exports, and all eight Streamlit pages passed. Phase 3 skipped spaCy name
recognition because its English model is unavailable on this host.

### Qualification scoring and coaching refinements

ATS keyword scoring now measures required skill and competency coverage across
the complete cleaned resume. Slash-separated skill alternatives count as one
requirement. For jobs without recognized skills, scoring measures coverage of
the JD vocabulary directly. Pairwise cosine remains available for comparing
interview answers and other free text. Curated aliases and directional
technology relationships avoid crediting a specific implementation from a
generic skill alone.

Rebalanced the rubric and retrained the local forest. The sparse Ada sample
scored 33.78 weighted and 37.20 forest. The expanded fixture with a 3.7 GPA,
Amazon internship, coursework and a project scored 82.25 weighted and 75.50
forest, covering three of four JD requirement groups. Distributed systems
remained a gap. These are synthetic calibration checks. The forest synthetic
holdout MAE was 2.398 points and R² was 0.966.

Cleaned PDF line breaks and bullet artifacts, recognized multiple role-header
formats, and added a conservative name fallback. Resume preview and document
exports share the same section order and use centered contact headers,
divider rules and indented bullets. Interview prompts now reference documented
achievement lines and technologies. Study plans include topic-specific
exercises and mock interview prompts.

Verification passed eight unit tests and the Streamlit walkthrough across
all eight pages, including resume and report downloads.

### Resume and report download audit

Confirmed that requirements.txt declares python-docx and fpdf2. Resume
and report exports now provide installation guidance when imports fail.
Ran `python -m scripts.verify_ada_exports` with the project-local export
dependencies. The supplied Ada Lovelace sample parsed UNC Chapel Hill
and all six listed skills. Google JD matches were Python and Java. Gaps
were C++, Go, Data structures, Algorithms, and Distributed systems.
Scores were 23.89 weighted ATS, 32.11 Random Forest, and 29.03 readiness.
The verification supplied the known fixture name for export because
spaCy person-name recognition is optional in this environment.

Verified output/perfect_resume.docx (36,709 bytes),
output/perfect_resume.pdf (1,122 bytes), and an in-memory report PDF.
Simulated missing docx and fpdf imports for both affected download paths
and confirmed the installation guidance.

### Windows image OCR fix

Added a local tesserocr backend for environments missing pytesseract or the
standalone Tesseract executable. Installed a Python 3.13 compatible wheel and
English Tesseract data inside the project. Real OCR recovered the expected
phrase from generated PNG, JPG, and JPEG samples using the same extraction
entry point as the Streamlit upload page.

### Phases 6–8 interview practice and Streamlit

Added tailored interview questions, five answer-scoring heuristics, Vosk
transcription for mono PCM WAV recordings, and pyttsx3 feedback audio.
Text answers and written feedback remain available when local audio assets
or hardware are missing. Live transcription and synthesis remain unverified
because this host lacks Vosk, its model, and pyttsx3.

Added the overview and eight Streamlit pages. Candidate analysis stays in
the current session, downloads are generated locally, and the server binds
to loopback with usage statistics disabled.

Verification passed for Python compilation, six pytest cases, Streamlit
server health, and the overview plus all eight pages in AppTest. The
walkthrough submitted pasted sample text, scored an interview answer,
generated a study plan, and verified both resume download buttons and the
candidate report PDF using the isolated export dependencies. It did not
exercise microphone hardware or file upload. NumPy/joblib emitted model
loading deprecation warnings without test failures.

### Phases 4 and 5 scoring and coaching

Implemented the six-category ATS rubric and prioritized recommendations.
The weighted rubric is the primary score and the trained Random Forest
provides a separate estimate from eight normalized features. Gap analysis
reports documented skill coverage, missing keywords and sections, estimated
experience alignment, and a weighted readiness score. Year-only dates give
an approximate duration and overlapping ranges are counted once.

The resume builder prioritizes documented JD skills, applies conservative
verb edits, and exports PDF and DOCX to the configured output directory.
The planner schedules Foundation, Practice, and Sharpening activities within
the daily time budget, including when multiple phases share a day.

`python -m scripts.verify_phase45 --strict` passed with fpdf2 2.9.0 and
python-docx 1.2.0 available in an isolated dependency directory. The
synthetic sample scored 43.40 weighted ATS, 42.41 Random Forest, and 63.36
readiness. It matched Python and SQL, flagged Docker as missing, preserved
the candidate's evidence in the rewrite, generated both formats, and
passed 1-, 2-, 3-, 7-, and 14-day itinerary checks. Export fixtures were
written to a temporary directory.

### Phase 3 document extraction and NLP

Implemented native PDF and DOCX extraction, local Tesseract OCR for
PNG/JPEG and scanned PDF pages, TF-IDF cosine similarity, TF-IDF/RAKE
keyword ranking, boundary-aware skill extraction, and job description
analysis. The resume parser uses explicit headings and the Phase 2
classifier, with spaCy person-name extraction when the local model is
available. DOCX extraction includes table text.

Run `python -m scripts.verify_phase3` for sample checks or add
`--strict` to make missing dependencies fail verification. The sample
passed contact, section, skill and JD assertions. Completeness was 100%
for the five expected sections. Cosine similarity was 7.29% for the
sample pair, 0% for unrelated text, and 100% for identical text.
Digital PDF, DOCX, scanned images, scanned PDF, and spaCy NER were skipped
in the first environment run because their required packages or model/binary
were unavailable. A complete document extraction smoke test remains pending.

### Phase 2 section classifier improvement

Added 76 hand-written synthetic examples in a separate CSV so seed
regeneration preserves them. Retained function words in TF-IDF and set
LinearSVC C to 2. Grouped seed accuracy increased from 58.1% to 88.7%
and macro F1 from 0.539 to 0.884. Seed recall for `other` rose from
0% to 66.7%. The curated examples scored 84.2% out of fold.
The original benchmark informed this revision, so these figures are
development results. A separate real-resume evaluation is still pending.
Refit the classifier and vectorizer on all 616 examples.

### [2026-11-24] Phase 2 local model training

Trained and saved the TF-IDF/LinearSVC pipeline, its fitted vectorizer, and
the 100-tree ATS random forest using scikit-learn 1.7.2.

- Section classifier reached 58.1% accuracy and 0.539 macro F1 across six
  folds that held out entire seed template families. The 85% target remains
  unmet. The `other` class had zero recall, so independently written labeled
  examples are needed before relying on generalization.
- ATS regressor reached 3.820 points MAE and 0.864 R² on 200 held-out synthetic
  examples. Targets use the eight-feature heuristic in `MODELS_EXPLAINED.md`
  with Gaussian noise (standard deviation 2). These metrics measure agreement
  with the synthetic heuristic. The six dashboard weights are configured separately.
- Final artifacts were refit on all available training rows after evaluation.

---

### [2026-11-24] Phase 1 implementation
**Status:** Foundation and seed datasets implemented. The proposed 2,000+ skill
taxonomy remains an expansion task; the reviewed starter inventory has 432 skills.

**Decisions:** Follow the implementation order in `CODEX_INSTRUCTIONS.md` where
it differs from the older plan. Use Streamlit, offline Vosk, SQLite, English,
and PDF/DOCX output. No external AI/LLM API dependency or invocation introduced.

**Created:** Configuration with eight ordered ATS model features, six scoring
weights summing to one, model paths including the ATS regressor, OCR and upload
settings; dependency manifest; Windows and Bash setup scripts; reproducible
offline data generator; foundation validator; README; ignore rules.

**Seed assets:** 540 synthetic section examples (60 per each of nine labels),
432 skills in three parser-compatible categories, 112 action verbs, eight
industry keyword groups, 204 interview questions, STAR/technical answer templates.
All personal details are fictional. Synthetic template variants require grouped
holdout evaluation in Phase 2; random row splitting would inflate metrics.

**Verification:** `python scripts/validate_foundation.py` passed schema, balance,
duplicate, path and scoring checks. `python -m compileall -q scripts` passed.
PowerShell parser reported no setup syntax errors. All 20 requirement declarations
parsed successfully with `packaging.requirements.Requirement`.

**Limitations:** Full package installation and Bash execution were not tested.
Host Python is 3.13.9; Python 3.10-3.12 is recommended for the combined dependency
set until installation is verified. OCR binaries, spaCy/NLTK/Vosk assets are not
installed by this work. No UI or trained models exist yet. The workspace is not
a Git repository.

**Next:** Phase 2 local training scripts, grouped section-classifier evaluation,
synthetic ATS-regressor training and saved model artifacts. Expand the skill
inventory with reviewed terms toward the planned 2,000+ entries.

---

### [2026-11-24 16:18] Planning Phase
**Action:** Created implementation plan
**Details:** Designed full architecture with 10 phases, 3 custom ML models, 6-page Streamlit UI, project log system. Plan awaiting user approval.

---


### [2026-11-24 16:40] New Features Added
**Action:** Added 2 major new modules to the plan
**Details:**
1. **Perfect Resume Builder** (`modules/perfect_resume_builder.py`) — Auto-generates an optimized, ATS-perfect resume as PDF/DOCX from user's data + JD. Uses template filling, verb strengthening, skill reordering, section optimization. Does NOT fabricate data.
2. **Interview Prep Planner** (`modules/interview_prep_planner.py`) — Generates a personalized day-wise study roadmap with 3 phases (Foundation → Practice → Sharpening), milestone checkpoints, practice question sets, and resource recommendations.

New UI pages added: `5_📝_Perfect_Resume.py`, `7_📅_Prep_Planner.py` (total: 8 pages now).
Timeline updated: ~35 hours total.

---


### [2026-11-24 16:51] Exported Documentation & Artifacts for Codex
**Action:** Exported all blueprint files into the root project directory (`d:\ai resume project\`)
**Files generated:**
1. `IMPLEMENTATION_PLAN.md` - Complete 10-phase specification, file layout, and code definitions.
2. `MODELS_EXPLAINED.md` - Complete mathematical details, algorithms, and training instructions for all 7 AI/ML models.
3. `CODEX_INSTRUCTIONS.md` - Master prompting and execution guide explicitly structured for Codex / automated coding agents.
4. `PROJECT_LOG.md` - Development timeline and project context for handoff between AI assistants.

---

### [2026-11-24 18:25] Bug Fix: Unicode Font & Export Permissions
**Action:** Resolved Unicode font error and file locking issues during PDF export
**Details:**
1. Installed missing packages: `python-docx`, `fpdf2`, `pdfplumber`, `pytesseract`, `pdf2image`.
2. Enhanced `modules/perfect_resume_builder.py`:
   - Automatically detects and loads Windows TrueType Unicode font (`C:/Windows/Fonts/arial.ttf`).
   - Normalizes and sanitizes text with NFKD and latin-1 replacement fallback so it never raises `ValueError("Provide a Unicode TTF font...")`.
   - Added `PermissionError` and `OSError` fallback handling if existing export files are locked by external viewers.
3. Verified with `scripts/verify_ada_exports.py` using Ada Lovelace's full resume against Google SWE JD.
4. All unit tests passed (`6 passed in 8.09s`).

---
