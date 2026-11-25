# 🤖 INSTRUCTIONS FOR CODEX / AI BUILDER

> **Target Agent / AI Model:** Codex, Claude, GPT-4, or any coding agent.
> **Project Goal:** Build a 100% local, API-free AI Resume Analyzer & Interview Coach for a college project.
> **Strict Rule:** **DO NOT USE ANY EXTERNAL AI / LLM APIs (NO OpenAI, Gemini, Claude, Cohere, HuggingFace Inference API, etc.)**. All machine learning, parsing, scoring, and text generation/templates MUST be implemented locally using scikit-learn, spaCy, NLTK, regex, Tesseract OCR, Vosk, and Python standard libraries.

---

## 📁 Source Documents in This Repository

Before generating or modifying code, refer to these complete reference documents located in the root folder:

1. **`IMPLEMENTATION_PLAN.md`**: Complete architectural specification, file-by-file code design, test suite, and phased roadmap.
2. **`MODELS_EXPLAINED.md`**: In-depth mathematical formulas, training methods, algorithms, and logic for all 7 local AI/ML components.
3. **`PROJECT_LOG.md`**: Running changelog and development status tracker. Always update this after major steps.

---

## 🏗️ Technical Architecture & Key Components

### 1. File Ingestion & OCR (`modules/ocr_engine.py`)
- Supported inputs: `.pdf`, `.docx`, `.png`, `.jpg`, `.jpeg`.
- PDF: Extract digital text via `pdfplumber`. If extracted text is fewer than 50 characters (scanned PDF), convert pages to images via `pdf2image` and run OCR using `pytesseract`.
- DOCX: Extract text using `python-docx`.
- Images: Run OCR using `pytesseract` with clean text post-processing.

### 2. Custom ML Model 1: Resume Section Classifier (`models/trained/section_classifier.pkl`)
- **Algorithm:** TF-IDF Vectorizer (`ngram_range=(1,2)`) + Linear Support Vector Machine (`LinearSVC`).
- **Classes:** `summary`, `education`, `experience`, `skills`, `projects`, `certifications`, `awards`, `contact`, `other`.
- **Training Script:** `models/training/train_section_classifier.py` using `data/training/resume_sections.csv`.

### 3. Custom ML Model 2: Semantic Similarity Engine (`nlp/similarity_engine.py`)
- **Algorithm:** `TfidfVectorizer` (sublinear TF, unigram to trigram) + Cosine Similarity.
- **Functionality:** Compares resume text with Job Description (JD). Calculates match percentage, lists matched keywords, and extracts critical JD keywords missing in the resume.

### 4. Custom ML Model 3: ATS Scoring Regressor (`models/trained/ats_regressor.pkl`)
- **Algorithm:** `RandomForestRegressor` trained on an 8-dimensional feature vector:
  1. `keyword_overlap_ratio` (35% weight)
  2. `section_completeness` (20% weight)
  3. `format_score` (15% weight - checks special characters, tabs, formatting anomalies)
  4. `has_quantification` (15% weight - regex check for metrics: %, $, numbers)
  5. `action_verb_ratio` (10% weight - matches against `data/training/action_verbs.json`)
  6. `word_count_normalized` (5% weight - optimal 400-800 words)
  7. `skill_match_ratio`
  8. `experience_relevance`
- Outputs an overall 0-100 ATS grade (`A`, `B`, `C`, `D`, `F`) and category-wise recommendations.

### 5. Resume Parser (`modules/resume_parser.py`)
- Extracts contact info (Email, Phone, LinkedIn, GitHub) via regex.
- Extracts candidate name via local `spaCy` NER (`en_core_web_sm`).
- Splits sections using custom Section Classifier.
- Matches technical and soft skills against `data/training/skills_database.json`.

### 6. Gap Analyzer (`modules/gap_analyzer.py`)
- Compares extracted skills and experience against JD requirements.
- Generates missing skills, missing sections, and actionable priority steps.

### 7. Perfect Resume Generator (`modules/perfect_resume_builder.py`)
- Automatically constructs an optimized resume:
  - Rewrites summary using tailored templates enriched with JD target keywords.
  - Reorders skills putting matching JD requirements at the top.
  - Replaces weak verbs with power action verbs.
  - Flags bullets that need quantitative data.
  - Generates downloadable `output/perfect_resume.pdf` (via `fpdf2`) and `output/perfect_resume.docx` (via `python-docx`).
  - **Does not hallucinate or invent fake credentials.**

### 8. Interview Preparation Planner (`modules/interview_prep_planner.py`)
- Takes available preparation timeline (e.g. 7, 14, 30 days) and hours/day.
- Organizes a 3-phase study roadmap:
  - Phase 1: Foundation (study missing skills)
  - Phase 2: Problem Solving & Mock Practice
  - Phase 3: Polish, Timing & Confidence
- Generates milestone checkpoints and curated free learning resources.

### 9. Interview Q&A + Speech Engine (`modules/qa_generator.py`, `modules/answer_evaluator.py`, `modules/speech_engine.py`)
- Generates 20 tailored interview questions (resume-specific, skill gap, behavioral STAR).
- Accepts user answer via text or voice recording (offline transcription via `Vosk`, text-to-speech feedback via `pyttsx3`).
- Evaluates answers across 5 dimensions: Relevance, Completeness, STAR Structure Detection, Specificity (metrics/names), and Confident Tone.

### 10. Frontend UI (`app.py` & `ui/pages/`)
- Streamlit multi-page application:
  - `app.py`: Overview & Quick Navigation
  - `1_📄_Upload_Resume.py`: File upload, OCR preview, extracted text
  - `2_📊_ATS_Analysis.py`: ATS Score dashboard, Plotly radar chart, breakdown
  - `3_🔍_Gap_Analysis.py`: Visual missing skills & experience gaps
  - `4_✏️_Customize_Resume.py`: Real-time bullet-by-bullet improvement suggestions
  - `5_📝_Perfect_Resume.py`: Generated optimized resume preview + PDF/DOCX download
  - `6_🎤_Interview_Prep.py`: Interactive Q&A simulator with audio & text scoring
  - `7_📅_Prep_Planner.py`: Personalized daily study roadmap & milestone tracker
  - `8_📑_Reports.py`: Comprehensive exportable candidate analysis report

---

## 🚀 Recommended Step-by-Step Implementation Order for Codex

When implementing this codebase, follow this sequential order:

1. **Phase 1: Project Setup & Seed Datasets**
   - Create `requirements.txt` and `config/config.yaml`.
   - Populate `data/training/skills_database.json`, `data/training/action_verbs.json`, `data/training/ats_keywords.json`, and `data/training/resume_sections.csv`.
   - Populate `data/interview/common_questions.json`.
2. **Phase 2: Training Scripts & Local Models**
   - Implement `models/training/train_section_classifier.py` and run it to produce `models/trained/section_classifier.pkl`.
   - Implement `models/training/train_ats_model.py` and run it to produce `models/trained/ats_regressor.pkl`.
3. **Phase 3: Core NLP & OCR Modules**
   - Implement `modules/ocr_engine.py`.
   - Implement `nlp/preprocessor.py`, `nlp/keyword_extractor.py`, and `nlp/similarity_engine.py`.
   - Implement `modules/resume_parser.py` and `modules/jd_analyzer.py`.
4. **Phase 4: Scoring & Gap Logic**
   - Implement `modules/ats_scorer.py` and `modules/gap_analyzer.py`.
5. **Phase 5: Resume Builder & Prep Planner**
   - Implement `modules/perfect_resume_builder.py` (PDF & DOCX generation).
   - Implement `modules/interview_prep_planner.py`.
6. **Phase 6: Interview Prep & Audio**
   - Implement `modules/qa_generator.py` and `modules/answer_evaluator.py`.
   - Implement `modules/speech_engine.py` (with Vosk and fallback).
7. **Phase 7: Streamlit UI**
   - Build `app.py` and all 8 page modules under `ui/pages/`.
   - Add chart components and styling.
8. **Phase 8: Tests & Logging**
   - Add unit tests under `tests/`.
   - Log completed milestones to `PROJECT_LOG.md`.
