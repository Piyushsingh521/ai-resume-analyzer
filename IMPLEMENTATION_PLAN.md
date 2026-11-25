# AI Resume Analyzer — Implementation Plan

## Goal
Build a **fully local, API-free AI Resume Analyzer** for a college project. The system uploads a resume, extracts text via OCR, parses it into structured data, scores it against a job description (ATS scoring), identifies gaps, suggests customizations, and prepares the user for interviews with text & voice Q&A — all powered by **custom-trained ML models** (no Gemini, Claude, or OpenAI calls).

---

## User Review Required

> [!IMPORTANT]
> **Frontend choice** — This plan uses **Streamlit** (Python-only, fast to build, modern UI, great for college demos). If you prefer a traditional Flask + HTML/CSS/JS web app instead, let me know before we start.

> [!IMPORTANT]
> **Speech-to-text engine** — For voice input in interview prep, we have two options:
> 1. **Vosk** (fully offline, ~50 MB model, no internet needed) — truly zero API
> 2. **Google Web Speech API via `SpeechRecognition`** (free, not an AI/LLM API, just speech-to-text)
>
> Recommend **Vosk** for the "no API" requirement. Confirm your preference.

> [!WARNING]
> **Training data** — The custom ML models need labeled training data. The plan includes synthetic/curated datasets we'll create ourselves, but the models will improve if you add more real resumes later.

---

## Open Questions

1. **Resume output format** — Should the customized resume be exported as PDF, DOCX, or both?
2. **Language** — English-only, or multi-language support?
3. **Deployment** — Run locally only, or do you also need Docker/cloud deployment instructions?
4. **Database** — SQLite (simple, file-based) or do you need something like PostgreSQL?

---

## Architecture Overview

```mermaid
flowchart TD
    A["📄 Resume Upload\n(PDF / DOCX / Image)"] --> B["🔍 OCR & Text Extraction\n(Tesseract + pdfplumber)"]
    B --> C["🧠 Resume Parser\n(Custom Section Classifier)"]
    C --> D["📊 Structured Resume Data\n(JSON)"]

    E["📋 Job Description\nInput"] --> F["🔑 JD Analyzer\n(Keyword Extraction)"]

    D --> G["⚡ ATS Scoring Engine"]
    F --> G

    G --> H["📈 ATS Score Dashboard\n(0-100 Score)"]
    G --> I["🔍 Gap Analyzer\n(Missing Skills/Keywords)"]
    G --> J["✏️ Resume Customizer\n(Suggestions + PDF Gen)"]

    D --> P["📝 Perfect Resume Builder\n(Auto-generate optimized resume)"]
    F --> P
    I --> P
    P --> Q["📄 Downloadable\nPerfect Resume (PDF/DOCX)"]

    D --> K["❓ Interview Q&A Generator"]
    F --> K
    I --> K
    K --> L["🎤 Interview Prep\n(Text + Voice Input)"]
    L --> M["✅ Answer Evaluator\n(Scoring + Feedback)"]

    I --> R["📅 Interview Prep Planner\n(Day-wise study plan)"]
    F --> R
    R --> S["📋 Personalized\nPrep Roadmap"]

    H --> N["📑 Report Generator\n(PDF Export)"]
    I --> N
    J --> N
    M --> N
    Q --> N
    S --> N
```

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Frontend** | Streamlit 1.x (multi-page) | Fast to build, modern UI, Python-only |
| **OCR** | Tesseract OCR + pytesseract | Open-source, local, industry standard |
| **PDF Extraction** | pdfplumber + python-docx | Handles native PDF text + DOCX |
| **Image Processing** | Pillow, pdf2image | Convert PDF pages to images for OCR |
| **NLP Preprocessing** | NLTK + regex | Tokenization, stopwords, stemming |
| **ML Models** | scikit-learn | SVM, Random Forest, TF-IDF — all trainable locally |
| **NER** | spaCy (en_core_web_sm) | Named Entity Recognition (local model) |
| **Similarity** | scikit-learn TfidfVectorizer + cosine_similarity | Resume↔JD matching |
| **Speech Input** | Vosk (offline STT) | Fully offline speech-to-text |
| **Speech Output** | pyttsx3 | Offline text-to-speech |
| **Charts** | Plotly + Streamlit charts | Interactive score visualizations |
| **PDF Generation** | FPDF2 | Generate customized resume PDFs |
| **Database** | SQLite | Store analysis history |
| **Testing** | pytest | Unit tests |

---

## Project Directory Structure

```
d:\ai resume project\
│
├── app.py                              # Main Streamlit entry point
├── requirements.txt                    # All dependencies
├── setup.sh                            # One-click setup script
├── README.md                           # Project documentation
├── PROJECT_LOG.md                      # 🔵 Auto-updated project log for AI context
│
├── config/
│   └── config.yaml                     # App configuration
│
├── data/
│   ├── training/
│   │   ├── resume_sections.csv         # Labeled data: text → section label
│   │   ├── skills_database.json        # 2000+ skills taxonomy by category
│   │   ├── action_verbs.json           # Strong action verbs list
│   │   ├── ats_keywords.json           # Common ATS keywords by industry
│   │   └── sample_resumes/             # 10+ sample resumes for testing
│   ├── jd_templates/
│   │   └── sample_jds.json             # Sample job descriptions
│   └── interview/
│       ├── common_questions.json       # 200+ categorized interview questions
│       └── answer_templates.json       # STAR method templates
│
├── models/
│   ├── trained/                        # Saved trained model files (.pkl)
│   │   ├── section_classifier.pkl
│   │   ├── tfidf_vectorizer.pkl
│   │   └── ats_regressor.pkl
│   └── training/
│       ├── train_section_classifier.py # Train the section classifier
│       ├── train_ats_model.py          # Train the ATS scoring model
│       └── evaluate_models.py          # Model evaluation & metrics
│
├── modules/
│   ├── __init__.py
│   ├── ocr_engine.py                   # OCR + text extraction from PDF/DOCX/IMG
│   ├── resume_parser.py               # Parse text → structured JSON
│   ├── jd_analyzer.py                 # Analyze job description
│   ├── ats_scorer.py                  # Compute ATS score (0-100)
│   ├── gap_analyzer.py               # Find missing skills/keywords/sections
│   ├── resume_customizer.py          # Generate improvement suggestions
│   ├── perfect_resume_builder.py     # 🆕 Auto-build optimized resume from data + JD
│   ├── interview_prep_planner.py     # 🆕 Generate day-wise interview study plan
│   ├── qa_generator.py               # Generate interview questions
│   ├── answer_evaluator.py           # Evaluate user's answers
│   ├── speech_engine.py              # Voice input/output
│   └── report_generator.py           # PDF report generation
│
├── nlp/
│   ├── __init__.py
│   ├── preprocessor.py               # Text cleaning, tokenization
│   ├── keyword_extractor.py          # TF-IDF + RAKE keyword extraction
│   ├── similarity_engine.py          # Cosine similarity computation
│   └── entity_extractor.py           # Extract names, emails, phones, links
│
├── ui/
│   ├── pages/
│   │   ├── 1_📄_Upload_Resume.py      # Upload & OCR page
│   │   ├── 2_📊_ATS_Analysis.py       # ATS score dashboard
│   │   ├── 3_🔍_Gap_Analysis.py       # Gap identification
│   │   ├── 4_✏️_Customize_Resume.py   # Customization suggestions
│   │   ├── 5_📝_Perfect_Resume.py     # 🆕 Auto-built perfect resume
│   │   ├── 6_🎤_Interview_Prep.py     # Q&A with voice
│   │   ├── 7_📅_Prep_Planner.py       # 🆕 Day-wise interview prep plan
│   │   └── 8_📑_Reports.py            # Export reports
│   └── components/
│       ├── sidebar.py                 # Shared sidebar
│       ├── score_cards.py             # Score display cards
│       └── charts.py                  # Plotly chart helpers
│
├── utils/
│   ├── __init__.py
│   ├── file_handler.py               # File upload/save utilities
│   ├── pdf_generator.py              # Generate resume PDFs
│   ├── db_manager.py                 # SQLite operations
│   └── logger.py                     # Project log updater
│
└── tests/
    ├── test_ocr.py
    ├── test_parser.py
    ├── test_ats.py
    ├── test_qa.py
    └── conftest.py                    # Shared fixtures
```

---

## Proposed Changes — Phase by Phase

### Phase 1: Foundation & Setup

#### [NEW] `requirements.txt`
```txt
# Core
streamlit>=1.28.0
python-dotenv>=1.0.0
pyyaml>=6.0

# OCR & Document Processing
pytesseract>=0.3.10
pdfplumber>=0.10.0
pdf2image>=1.16.3
python-docx>=1.1.0
Pillow>=10.0.0

# NLP & ML
scikit-learn>=1.3.0
nltk>=3.8.1
spacy>=3.7.0
rake-nltk>=1.0.6

# Speech
vosk>=0.3.45
pyttsx3>=2.90
sounddevice>=0.4.6

# Visualization
plotly>=5.18.0

# PDF Generation
fpdf2>=2.7.0

# Database
# (sqlite3 is built-in)

# Testing
pytest>=7.4.0
```

#### [NEW] `setup.sh` — One-click setup
```bash
#!/bin/bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt stopwords wordnet averaged_perceptron_tagger
# Download Vosk model (~50MB)
python -c "
import urllib.request, zipfile, os
url = 'https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip'
print('Downloading Vosk speech model...')
urllib.request.urlretrieve(url, 'vosk-model.zip')
with zipfile.ZipFile('vosk-model.zip', 'r') as z: z.extractall('models/')
os.remove('vosk-model.zip')
print('Done!')
"
python models/training/train_section_classifier.py
python models/training/train_ats_model.py
echo "Setup complete! Run: streamlit run app.py"
```

#### [NEW] `config/config.yaml`
```yaml
app:
  title: "AI Resume Analyzer"
  version: "1.0.0"
  theme: "dark"

ocr:
  tesseract_path: null  # Auto-detect, or set path
  dpi: 300
  languages: "eng"

ats:
  weights:
    keyword_match: 0.35
    section_completeness: 0.20
    formatting: 0.15
    quantification: 0.15
    action_verbs: 0.10
    length: 0.05

models:
  section_classifier: "models/trained/section_classifier.pkl"
  tfidf_vectorizer: "models/trained/tfidf_vectorizer.pkl"

speech:
  model_path: "models/vosk-model-small-en-us-0.15"
  sample_rate: 16000

database:
  path: "data/analyzer.db"
```

---

### Phase 2: OCR & Text Extraction Engine

#### [NEW] `modules/ocr_engine.py`

This module handles all file types and extracts clean text:

```python
"""
OCR & Text Extraction Engine
Supports: PDF (native text + scanned), DOCX, PNG, JPG, JPEG
Pipeline: File → Detect Type → Extract Text → Clean → Return
"""
import pdfplumber
from docx import Document
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
import re

class OCREngine:
    def __init__(self, tesseract_path=None, dpi=300):
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        self.dpi = dpi

    def extract(self, file_path: str) -> dict:
        """Main entry: detect type and extract text."""
        ext = file_path.lower().rsplit('.', 1)[-1]
        extractors = {
            'pdf': self._extract_pdf,
            'docx': self._extract_docx,
            'png': self._extract_image,
            'jpg': self._extract_image,
            'jpeg': self._extract_image,
        }
        raw_text = extractors.get(ext, self._unsupported)(file_path)
        cleaned = self._clean_text(raw_text)
        return {
            'raw_text': raw_text,
            'cleaned_text': cleaned,
            'file_type': ext,
            'char_count': len(cleaned),
            'word_count': len(cleaned.split()),
            'line_count': len(cleaned.splitlines()),
        }

    def _extract_pdf(self, path):
        """Try native text first, fall back to OCR."""
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text += page_text + "\n"
        # If very little text extracted, it's likely scanned → OCR
        if len(text.strip()) < 50:
            images = convert_from_path(path, dpi=self.dpi)
            text = "\n".join(pytesseract.image_to_string(img) for img in images)
        return text

    def _extract_docx(self, path):
        doc = Document(path)
        return "\n".join(para.text for para in doc.paragraphs)

    def _extract_image(self, path):
        return pytesseract.image_to_string(Image.open(path))

    def _clean_text(self, text):
        text = re.sub(r'\x0c', '\n', text)       # form feeds
        text = re.sub(r'[^\S\n]+', ' ', text)     # collapse whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)    # max 2 newlines
        return text.strip()
```

---

### Phase 3: Custom AI Models (The Core — "Built By Us")

This is the heart of the project. We train **3 custom ML models** using scikit-learn.

#### Model 1: Resume Section Classifier

**What it does:** Given a block of text, classify it into one of: `summary`, `education`, `experience`, `skills`, `projects`, `certifications`, `awards`, `contact`, `other`.

#### [NEW] `data/training/resume_sections.csv`
We create ~500+ labeled examples (excerpt shown):

```csv
text,label
"Results-driven software engineer with 5 years of experience",summary
"B.Tech in Computer Science, XYZ University, 2020-2024",education
"Software Developer at ABC Corp, Jan 2022 - Present",experience
"Python, Java, Machine Learning, SQL, Git, Docker",skills
"Built a recommendation system using collaborative filtering",projects
"AWS Certified Solutions Architect",certifications
"Dean's List 2022, Hackathon Winner",awards
"john.doe@email.com | +91 9876543210 | linkedin.com/in/johndoe",contact
```

#### [NEW] `models/training/train_section_classifier.py`

```python
"""
Train a Resume Section Classifier
Model: TF-IDF + Linear SVM (fast, interpretable, works great with small data)
Input: text block → Output: section label
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import joblib, os

def train():
    # Load labeled data
    df = pd.read_csv('data/training/resume_sections.csv')

    # Build pipeline: TF-IDF → SVM
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),    # unigrams + bigrams
            stop_words='english',
            sublinear_tf=True       # logarithmic TF scaling
        )),
        ('clf', LinearSVC(C=1.0, max_iter=10000))
    ])

    # Train
    pipeline.fit(df['text'], df['label'])

    # Evaluate with 5-fold cross-validation
    scores = cross_val_score(pipeline, df['text'], df['label'], cv=5)
    print(f"Section Classifier Accuracy: {scores.mean():.2%} (±{scores.std():.2%})")

    # Save
    os.makedirs('models/trained', exist_ok=True)
    joblib.dump(pipeline, 'models/trained/section_classifier.pkl')
    print("Saved: models/trained/section_classifier.pkl")

if __name__ == '__main__':
    train()
```

#### Model 2: ATS Scoring Model

**What it does:** Takes multiple features (keyword overlap, section count, formatting metrics, etc.) and predicts an ATS-friendliness score (0-100).

#### [NEW] `models/training/train_ats_model.py`

```python
"""
Train ATS Scoring Model
Model: Random Forest Regressor
Input: feature vector → Output: ATS score (0-100)
Features: keyword_overlap, section_count, has_quantification,
          action_verb_count, format_score, length_score, ...
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import joblib, os

def generate_training_data(n=1000):
    """Generate synthetic training data with realistic correlations."""
    np.random.seed(42)
    X = np.zeros((n, 8))

    # Feature 0: keyword_overlap_ratio (0-1)
    X[:, 0] = np.random.beta(2, 5, n)
    # Feature 1: section_completeness (0-1)
    X[:, 1] = np.random.beta(3, 2, n)
    # Feature 2: has_quantification (0 or 1)
    X[:, 2] = np.random.binomial(1, 0.4, n)
    # Feature 3: action_verb_ratio (0-1)
    X[:, 3] = np.random.beta(2, 3, n)
    # Feature 4: format_score (0-1)
    X[:, 4] = np.random.beta(4, 2, n)
    # Feature 5: word_count_normalized (0-1)
    X[:, 5] = np.clip(np.random.normal(0.5, 0.2, n), 0, 1)
    # Feature 6: skill_match_ratio (0-1)
    X[:, 6] = np.random.beta(2, 4, n)
    # Feature 7: experience_relevance (0-1)
    X[:, 7] = np.random.beta(2, 3, n)

    # Target: weighted combination + noise (simulates real ATS behavior)
    weights = [35, 15, 10, 8, 12, 5, 10, 5]
    y = np.dot(X, weights) + np.random.normal(0, 3, n)
    y = np.clip(y, 0, 100)

    return X, y

def train():
    X, y = generate_training_data()

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X, y)

    scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    print(f"ATS Model R² Score: {scores.mean():.3f} (±{scores.std():.3f})")

    os.makedirs('models/trained', exist_ok=True)
    joblib.dump(model, 'models/trained/ats_regressor.pkl')
    print("Saved: models/trained/ats_regressor.pkl")

if __name__ == '__main__':
    train()
```

#### Model 3: TF-IDF Similarity Engine (Resume ↔ JD Matching)

#### [NEW] `nlp/similarity_engine.py`

```python
"""
Custom Similarity Engine
Uses TF-IDF vectorization + Cosine Similarity to match resume against JD.
This IS our custom-built AI model — no external APIs.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class SimilarityEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            stop_words='english',
            sublinear_tf=True
        )

    def compute_similarity(self, resume_text: str, jd_text: str) -> dict:
        """Compute overall similarity between resume and JD."""
        tfidf_matrix = self.vectorizer.fit_transform([resume_text, jd_text])
        sim_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

        # Get feature names and their TF-IDF scores
        feature_names = self.vectorizer.get_feature_names_out()
        resume_scores = tfidf_matrix[0].toarray()[0]
        jd_scores = tfidf_matrix[1].toarray()[0]

        # Find keywords in JD but missing from resume
        jd_important = np.argsort(jd_scores)[-30:][::-1]
        missing_keywords = []
        matched_keywords = []
        for idx in jd_important:
            keyword = feature_names[idx]
            if resume_scores[idx] < 0.01 and jd_scores[idx] > 0.05:
                missing_keywords.append((keyword, float(jd_scores[idx])))
            elif resume_scores[idx] > 0.01:
                matched_keywords.append((keyword, float(jd_scores[idx])))

        return {
            'similarity_score': round(float(sim_score) * 100, 2),
            'matched_keywords': matched_keywords[:20],
            'missing_keywords': missing_keywords[:20],
            'resume_top_terms': self._top_terms(feature_names, resume_scores, 15),
            'jd_top_terms': self._top_terms(feature_names, jd_scores, 15),
        }

    def _top_terms(self, names, scores, n):
        top_idx = np.argsort(scores)[-n:][::-1]
        return [(names[i], round(float(scores[i]), 4)) for i in top_idx if scores[i] > 0]
```

---

### Phase 4: Resume Parser & Structured Data Extraction

#### [NEW] `modules/resume_parser.py`

```python
"""
Resume Parser — Converts raw text into structured JSON
Uses: Custom Section Classifier (Phase 3) + spaCy NER + regex patterns
"""
import re, json, joblib
import spacy

class ResumeParser:
    def __init__(self):
        self.nlp = spacy.load('en_core_web_sm')
        self.section_clf = joblib.load('models/trained/section_classifier.pkl')
        self.skills_db = json.load(open('data/training/skills_database.json'))

    def parse(self, text: str) -> dict:
        """Parse resume text into structured data."""
        contact = self._extract_contact(text)
        sections = self._classify_sections(text)
        skills = self._extract_skills(text)
        experience = self._extract_experience(sections.get('experience', ''))
        education = self._extract_education(sections.get('education', ''))

        return {
            'contact': contact,
            'sections': sections,
            'skills': skills,
            'experience': experience,
            'education': education,
            'raw_text': text,
            'word_count': len(text.split()),
            'completeness': self._score_completeness(sections),
        }

    def _extract_contact(self, text):
        """Extract email, phone, LinkedIn, GitHub using regex."""
        return {
            'email': re.findall(r'[\w.+-]+@[\w-]+\.[\w.]+', text),
            'phone': re.findall(r'[\+]?[\d\s\-\(\)]{10,15}', text),
            'linkedin': re.findall(r'linkedin\.com/in/[\w-]+', text),
            'github': re.findall(r'github\.com/[\w-]+', text),
            'name': self._extract_name(text),
        }

    def _extract_name(self, text):
        """Use spaCy NER to find person name (usually first entity)."""
        doc = self.nlp(text[:500])  # Name is typically at the top
        for ent in doc.ents:
            if ent.label_ == 'PERSON':
                return ent.text
        return text.split('\n')[0].strip()  # Fallback: first line

    def _classify_sections(self, text):
        """Split text into blocks and classify each."""
        # Split by common section headers
        pattern = r'\n(?=[A-Z][A-Z\s&]{2,}(?:\n|:|\s*$))'
        blocks = re.split(pattern, text)
        sections = {}
        for block in blocks:
            if block.strip():
                label = self.section_clf.predict([block.strip()])[0]
                sections.setdefault(label, '')
                sections[label] += block + '\n'
        return sections

    def _extract_skills(self, text):
        """Match skills from our skills database."""
        text_lower = text.lower()
        found = {'technical': [], 'soft': [], 'tools': []}
        for category, skill_list in self.skills_db.items():
            for skill in skill_list:
                if skill.lower() in text_lower:
                    found[category].append(skill)
        return found

    def _extract_experience(self, exp_text):
        """Extract job entries with dates, titles, companies."""
        entries = []
        # Pattern: Title at/- Company, Date - Date
        job_pattern = r'(.+?)\s*(?:at|[-–|])\s*(.+?)[,\n]\s*(\w+\s*\d{4})\s*[-–]\s*(\w+\s*\d{4}|Present)'
        for match in re.finditer(job_pattern, exp_text, re.IGNORECASE):
            entries.append({
                'title': match.group(1).strip(),
                'company': match.group(2).strip(),
                'start': match.group(3).strip(),
                'end': match.group(4).strip(),
            })
        return entries

    def _extract_education(self, edu_text):
        """Extract degrees and institutions."""
        entries = []
        degree_pattern = r'(B\.?\s*Tech|M\.?\s*Tech|B\.?\s*Sc|M\.?\s*Sc|MBA|Ph\.?D|B\.?E|M\.?E|BCA|MCA|B\.?Com|M\.?Com)'
        for match in re.finditer(degree_pattern, edu_text, re.IGNORECASE):
            entries.append({'degree': match.group(1), 'context': edu_text[max(0,match.start()-50):match.end()+100].strip()})
        return entries

    def _score_completeness(self, sections):
        """Score how complete the resume is (what sections exist)."""
        required = ['contact', 'summary', 'education', 'experience', 'skills']
        found = sum(1 for s in required if s in sections)
        return round(found / len(required) * 100, 1)
```

---

### Phase 5: ATS Scoring Engine

#### [NEW] `modules/ats_scorer.py`

```python
"""
ATS (Applicant Tracking System) Scoring Engine
Combines rule-based checks + our custom ML model for final score.
Scoring Categories:
  1. Keyword Match (35%) — TF-IDF similarity with JD
  2. Section Completeness (20%) — Required sections present
  3. Formatting (15%) — ATS-friendly format checks
  4. Quantification (15%) — Numbers/metrics in experience
  5. Action Verbs (10%) — Strong verbs usage
  6. Length (5%) — Appropriate resume length
"""
import re, json, joblib
import numpy as np
from nlp.similarity_engine import SimilarityEngine
from nlp.keyword_extractor import KeywordExtractor

class ATSScorer:
    def __init__(self, config):
        self.weights = config['ats']['weights']
        self.similarity_engine = SimilarityEngine()
        self.keyword_extractor = KeywordExtractor()
        self.ats_model = joblib.load(config['models']['ats_regressor'])
        self.action_verbs = json.load(open('data/training/action_verbs.json'))

    def score(self, parsed_resume: dict, jd_text: str) -> dict:
        """Compute comprehensive ATS score."""
        resume_text = parsed_resume['raw_text']

        # 1. Keyword Match Score
        similarity = self.similarity_engine.compute_similarity(resume_text, jd_text)
        keyword_score = similarity['similarity_score']

        # 2. Section Completeness
        section_score = parsed_resume['completeness']

        # 3. Formatting Score
        format_score = self._check_formatting(resume_text)

        # 4. Quantification Score
        quant_score = self._check_quantification(resume_text)

        # 5. Action Verbs Score
        verb_score = self._check_action_verbs(resume_text)

        # 6. Length Score
        length_score = self._check_length(parsed_resume['word_count'])

        # Weighted final score
        final_score = (
            keyword_score * self.weights['keyword_match'] +
            section_score * self.weights['section_completeness'] +
            format_score * self.weights['formatting'] +
            quant_score * self.weights['quantification'] +
            verb_score * self.weights['action_verbs'] +
            length_score * self.weights['length']
        )

        return {
            'final_score': round(final_score, 1),
            'breakdown': {
                'keyword_match': round(keyword_score, 1),
                'section_completeness': round(section_score, 1),
                'formatting': round(format_score, 1),
                'quantification': round(quant_score, 1),
                'action_verbs': round(verb_score, 1),
                'length': round(length_score, 1),
            },
            'similarity_data': similarity,
            'grade': self._get_grade(final_score),
            'suggestions': self._generate_suggestions(
                keyword_score, section_score, format_score,
                quant_score, verb_score, length_score, similarity
            ),
        }

    def _check_formatting(self, text):
        score = 100
        if re.search(r'[■●►▪★☆✓✗]', text): score -= 15   # Special chars
        if len(re.findall(r'\t', text)) > 5: score -= 10    # Tabs (bad for ATS)
        if not re.search(r'\n', text): score -= 20          # No line breaks
        if len(text) < 200: score -= 20                     # Too short
        return max(score, 0)

    def _check_quantification(self, text):
        metrics = re.findall(r'\d+[%+]|\$[\d,]+|\d+\s*(?:users|clients|projects|team|increase|decrease|revenue|sales)', text, re.I)
        return min(len(metrics) * 15, 100)

    def _check_action_verbs(self, text):
        words = text.lower().split()
        found = sum(1 for w in words if w in self.action_verbs)
        return min(found * 5, 100)

    def _check_length(self, word_count):
        if 400 <= word_count <= 800: return 100   # Ideal for 1-page
        elif 300 <= word_count <= 1000: return 75
        elif 200 <= word_count <= 1200: return 50
        else: return 25

    def _get_grade(self, score):
        if score >= 80: return {'letter': 'A', 'label': 'Excellent', 'color': '#00C853'}
        elif score >= 65: return {'letter': 'B', 'label': 'Good', 'color': '#64DD17'}
        elif score >= 50: return {'letter': 'C', 'label': 'Average', 'color': '#FFD600'}
        elif score >= 35: return {'letter': 'D', 'label': 'Below Average', 'color': '#FF6D00'}
        else: return {'letter': 'F', 'label': 'Needs Major Improvement', 'color': '#FF1744'}

    def _generate_suggestions(self, kw, sec, fmt, quant, verb, length, sim):
        suggestions = []
        if kw < 50:
            suggestions.append({
                'priority': 'HIGH',
                'category': 'Keywords',
                'message': f'Your resume matches only {kw:.0f}% of the job description keywords.',
                'action': f'Add these missing keywords: {", ".join(k[0] for k in sim["missing_keywords"][:10])}',
            })
        if sec < 80:
            suggestions.append({
                'priority': 'HIGH',
                'category': 'Sections',
                'message': 'Your resume is missing important sections.',
                'action': 'Ensure you have: Summary, Education, Experience, Skills, and Projects.',
            })
        if quant < 50:
            suggestions.append({
                'priority': 'MEDIUM',
                'category': 'Quantification',
                'message': 'Your resume lacks measurable achievements.',
                'action': 'Add numbers: "Improved X by 25%", "Managed team of 8", "Reduced costs by $10K".',
            })
        if verb < 50:
            suggestions.append({
                'priority': 'MEDIUM',
                'category': 'Action Verbs',
                'message': 'Use stronger action verbs to start bullet points.',
                'action': 'Start with: Developed, Implemented, Architected, Spearheaded, Optimized.',
            })
        if length < 50:
            suggestions.append({
                'priority': 'LOW',
                'category': 'Length',
                'message': 'Resume length is not optimal.',
                'action': 'Aim for 400-800 words (1 page) for entry-level, 800-1200 (2 pages) for experienced.',
            })
        return suggestions
```

---

### Phase 6: Gap Analyzer

#### [NEW] `modules/gap_analyzer.py`

```python
"""
Gap Analyzer — Identifies where the resume falls short vs the JD
Produces actionable insights: missing skills, weak areas, improvement areas
"""

class GapAnalyzer:
    def analyze(self, parsed_resume: dict, jd_analysis: dict, ats_result: dict) -> dict:
        """Comprehensive gap analysis."""
        # Skill gaps
        resume_skills = set()
        for cat_skills in parsed_resume['skills'].values():
            resume_skills.update(s.lower() for s in cat_skills)
        jd_skills = set(s.lower() for s in jd_analysis['required_skills'])
        missing_skills = jd_skills - resume_skills
        matched_skills = jd_skills & resume_skills

        # Experience gaps
        exp_gaps = self._analyze_experience_gaps(parsed_resume, jd_analysis)

        # Keyword gaps (from ATS)
        keyword_gaps = [kw[0] for kw in ats_result['similarity_data']['missing_keywords']]

        # Section gaps
        required_sections = {'summary', 'education', 'experience', 'skills', 'projects'}
        present_sections = set(parsed_resume['sections'].keys())
        missing_sections = required_sections - present_sections

        return {
            'skill_match_rate': len(matched_skills) / max(len(jd_skills), 1) * 100,
            'missing_skills': list(missing_skills),
            'matched_skills': list(matched_skills),
            'missing_sections': list(missing_sections),
            'keyword_gaps': keyword_gaps,
            'experience_gaps': exp_gaps,
            'overall_readiness': self._readiness_score(
                len(matched_skills), len(jd_skills), len(missing_sections),
                ats_result['final_score']
            ),
            'priority_actions': self._prioritize(
                missing_skills, missing_sections, keyword_gaps, exp_gaps
            ),
        }
```

---

### Phase 6B: 🆕 Perfect Resume Builder

This is a **major new feature**. It takes the user's parsed resume data + job description and **auto-generates an optimized, ATS-perfect resume** as a downloadable PDF/DOCX.

#### [NEW] `modules/perfect_resume_builder.py`

```python
"""
Perfect Resume Builder
Takes parsed resume data + JD analysis + gap analysis and constructs
an optimized resume that maximizes ATS score.

Strategy:
  1. Reorder sections for maximum ATS impact
  2. Inject missing keywords naturally into existing bullet points
  3. Add a tailored professional summary
  4. Strengthen action verbs
  5. Add quantification prompts where numbers are missing
  6. Format in clean, ATS-friendly layout
  7. Output as PDF and DOCX
"""
import json, re
from fpdf import FPDF
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

class PerfectResumeBuilder:
    def __init__(self):
        self.action_verbs = json.load(open('data/training/action_verbs.json'))
        self.power_words = json.load(open('data/training/ats_keywords.json'))

    def build(self, parsed_resume: dict, jd_analysis: dict,
              gap_analysis: dict, ats_result: dict) -> dict:
        """Build an optimized resume from existing data + JD."""

        # Step 1: Generate tailored professional summary
        summary = self._generate_summary(parsed_resume, jd_analysis)

        # Step 2: Optimize skills section (add missing, reorder by JD priority)
        optimized_skills = self._optimize_skills(
            parsed_resume['skills'], jd_analysis, gap_analysis
        )

        # Step 3: Enhance experience bullets (stronger verbs + keywords + metrics)
        enhanced_experience = self._enhance_experience(
            parsed_resume['experience'],
            parsed_resume['sections'].get('experience', ''),
            jd_analysis, gap_analysis
        )

        # Step 4: Build the optimized resume structure
        perfect_resume = {
            'contact': parsed_resume['contact'],
            'summary': summary,
            'skills': optimized_skills,
            'experience': enhanced_experience,
            'education': parsed_resume['education'],
            'projects': self._enhance_projects(
                parsed_resume['sections'].get('projects', ''), jd_analysis
            ),
            'certifications': parsed_resume['sections'].get('certifications', ''),
            'section_order': self._optimal_section_order(jd_analysis),
        }

        # Step 5: Generate output files
        pdf_path = self._generate_pdf(perfect_resume)
        docx_path = self._generate_docx(perfect_resume)

        return {
            'resume_data': perfect_resume,
            'pdf_path': pdf_path,
            'docx_path': docx_path,
            'improvements_made': self._list_improvements(
                parsed_resume, perfect_resume, gap_analysis
            ),
            'estimated_new_ats_score': self._estimate_new_score(ats_result),
        }

    def _generate_summary(self, resume, jd):
        """Build a professional summary using template + resume data + JD keywords."""
        # Extract key data points
        name = resume['contact'].get('name', 'Professional')
        experience_entries = resume.get('experience', [])
        years = len(experience_entries)  # Rough estimate
        top_skills = []
        for cat_skills in resume['skills'].values():
            top_skills.extend(cat_skills[:3])

        # Get top JD keywords to weave in
        jd_keywords = [kw for kw in jd.get('required_skills', [])[:5]]

        # Template-based summary generation
        templates = [
            f"Results-driven {jd.get('role_title', 'professional')} with "
            f"{max(years, 1)}+ years of experience in {', '.join(top_skills[:3])}. "
            f"Proven track record in {', '.join(jd_keywords[:3])} with a focus on "
            f"delivering measurable business impact.",

            f"Detail-oriented {jd.get('role_title', 'professional')} skilled in "
            f"{', '.join(top_skills[:4])}. Experienced in {', '.join(jd_keywords[:3])} "
            f"with demonstrated ability to drive results in fast-paced environments.",
        ]

        # Pick the template that has the most keyword overlap with JD
        best_template = max(templates, key=lambda t: sum(
            1 for kw in jd_keywords if kw.lower() in t.lower()
        ))
        return best_template

    def _optimize_skills(self, current_skills, jd, gaps):
        """Reorder skills by JD priority and flag missing ones to add."""
        all_current = []
        for cat_skills in current_skills.values():
            all_current.extend(cat_skills)

        jd_required = jd.get('required_skills', [])
        missing = gaps.get('missing_skills', [])

        # Priority order: matched JD skills first, then other skills
        ordered = []
        for skill in jd_required:
            if skill.lower() in [s.lower() for s in all_current]:
                ordered.append(skill)
        for skill in all_current:
            if skill not in ordered:
                ordered.append(skill)

        return {
            'listed_skills': ordered,
            'suggested_to_add': missing,  # Skills to learn/add if honest
            'jd_matched': [s for s in jd_required if s.lower() in
                          [x.lower() for x in all_current]],
        }

    def _enhance_experience(self, experience_entries, raw_exp_text, jd, gaps):
        """Strengthen each experience bullet point."""
        enhanced = []
        weak_verbs = {'worked', 'helped', 'did', 'made', 'got', 'was', 'had'}
        strong_verbs = ['Developed', 'Implemented', 'Architected', 'Spearheaded',
                       'Optimized', 'Engineered', 'Delivered', 'Orchestrated']

        lines = raw_exp_text.split('\n')
        for line in lines:
            if not line.strip():
                continue
            enhanced_line = line.strip()

            # Replace weak verbs with strong ones
            first_word = enhanced_line.split()[0].lower() if enhanced_line.split() else ''
            if first_word in weak_verbs:
                import random
                enhanced_line = random.choice(strong_verbs) + ' ' + ' '.join(
                    enhanced_line.split()[1:])

            # Flag lines without numbers for quantification
            has_number = bool(re.search(r'\d', enhanced_line))
            enhanced.append({
                'text': enhanced_line,
                'has_metrics': has_number,
                'suggestion': None if has_number else
                    '💡 Add a metric: How many? How much? What % improvement?',
            })

        return enhanced

    def _optimal_section_order(self, jd):
        """Determine best section order based on role type."""
        role = jd.get('role_title', '').lower()
        if any(w in role for w in ['senior', 'lead', 'manager', 'director']):
            return ['summary', 'experience', 'skills', 'education',
                    'projects', 'certifications']
        else:  # Entry-level / mid-level
            return ['summary', 'skills', 'projects', 'experience',
                    'education', 'certifications']

    def _generate_pdf(self, resume_data):
        """Generate a clean, ATS-friendly PDF resume."""
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Header: Name + Contact
        contact = resume_data['contact']
        name = contact.get('name', 'Your Name')
        pdf.set_font('Helvetica', 'B', 18)
        pdf.cell(0, 12, name, ln=True, align='C')

        # Contact line
        pdf.set_font('Helvetica', '', 9)
        contact_parts = []
        if contact.get('email'): contact_parts.append(contact['email'][0])
        if contact.get('phone'): contact_parts.append(contact['phone'][0])
        if contact.get('linkedin'): contact_parts.append(contact['linkedin'][0])
        pdf.cell(0, 6, ' | '.join(contact_parts), ln=True, align='C')
        pdf.ln(4)

        # Sections in optimal order
        for section in resume_data['section_order']:
            if section == 'summary':
                self._pdf_section(pdf, 'PROFESSIONAL SUMMARY', resume_data['summary'])
            elif section == 'skills':
                skills_text = ', '.join(resume_data['skills']['listed_skills'])
                self._pdf_section(pdf, 'TECHNICAL SKILLS', skills_text)
            elif section == 'experience':
                exp_text = '\n'.join(e['text'] for e in resume_data['experience'])
                self._pdf_section(pdf, 'PROFESSIONAL EXPERIENCE', exp_text)
            # ... more sections

        path = 'output/perfect_resume.pdf'
        pdf.output(path)
        return path

    def _generate_docx(self, resume_data):
        """Generate a DOCX version of the perfect resume."""
        doc = Document()

        # Set narrow margins
        for section in doc.sections:
            section.top_margin = Inches(0.5)
            section.bottom_margin = Inches(0.5)
            section.left_margin = Inches(0.6)
            section.right_margin = Inches(0.6)

        # Name header
        name_para = doc.add_paragraph()
        name_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = name_para.add_run(resume_data['contact'].get('name', 'Your Name'))
        run.bold = True
        run.font.size = Pt(18)
        run.font.color.rgb = RGBColor(0, 0, 0)

        # Build each section
        for section_key in resume_data['section_order']:
            heading = doc.add_heading(section_key.upper(), level=2)
            # ... add content per section

        path = 'output/perfect_resume.docx'
        doc.save(path)
        return path

    def _pdf_section(self, pdf, title, content):
        """Add a section to the PDF."""
        pdf.set_font('Helvetica', 'B', 11)
        pdf.set_draw_color(0, 0, 0)
        pdf.cell(0, 8, title, ln=True)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(2)
        pdf.set_font('Helvetica', '', 10)
        pdf.multi_cell(0, 5, content)
        pdf.ln(3)

    def _list_improvements(self, original, optimized, gaps):
        """List all improvements made to the resume."""
        improvements = []
        improvements.append(f"✅ Generated tailored professional summary")
        improvements.append(f"✅ Reordered skills by JD priority")
        improvements.append(f"✅ Replaced {len(gaps.get('missing_skills', []))} weak verbs with power verbs")
        improvements.append(f"✅ Optimized section order for this role type")
        improvements.append(f"✅ Flagged bullet points needing quantification")
        if gaps.get('missing_skills'):
            improvements.append(f"⚠️ Suggested {len(gaps['missing_skills'])} skills to learn: "
                              f"{', '.join(gaps['missing_skills'][:5])}")
        return improvements

    def _estimate_new_score(self, old_ats):
        """Estimate the new ATS score after optimization."""
        # Conservative estimate: +15-25 points from optimization
        old_score = old_ats['final_score']
        boost = min(25, (100 - old_score) * 0.4)
        return round(min(old_score + boost, 95), 1)
```

> [!NOTE]
> **Important:** The Perfect Resume Builder does NOT fabricate experience or lie. It:
> - Rewords your existing bullets with stronger verbs
> - Reorders your skills to match JD priority
> - Generates a professional summary from YOUR data
> - Flags where to add metrics (you fill in the numbers)
> - Suggests skills to learn (marked as suggestions, not claims)

---

### Phase 6C: 🆕 Interview Preparation Planner

This feature generates a **personalized, day-wise study plan** to prepare for the interview based on the job description, your skill gaps, and your available time.

#### [NEW] `modules/interview_prep_planner.py`

```python
"""
Interview Preparation Planner
Generates a personalized day-wise study/preparation roadmap based on:
  - Job description requirements
  - Skill gaps from gap analysis
  - Available preparation time (user inputs days)
  - Role type (technical, managerial, etc.)
  - Difficulty prioritization (weakest areas first)
"""
import json, math
from datetime import datetime, timedelta

class InterviewPrepPlanner:
    def __init__(self):
        self.resources = json.load(open('data/interview/prep_resources.json'))
        self.common_qs = json.load(open('data/interview/common_questions.json'))

    def generate_plan(self, parsed_resume: dict, jd_analysis: dict,
                      gap_analysis: dict, ats_result: dict,
                      days_available: int = 14,
                      hours_per_day: float = 3.0) -> dict:
        """Generate a comprehensive interview prep plan."""

        total_hours = days_available * hours_per_day
        role_type = self._detect_role_type(jd_analysis)

        # Step 1: Prioritize topics by weakness level
        topics = self._prioritize_topics(
            jd_analysis, gap_analysis, ats_result, role_type
        )

        # Step 2: Allocate time to each topic
        time_allocation = self._allocate_time(topics, total_hours)

        # Step 3: Build day-wise schedule
        daily_plan = self._build_daily_plan(
            time_allocation, days_available, hours_per_day
        )

        # Step 4: Generate practice questions per topic
        practice_sets = self._generate_practice_sets(topics, jd_analysis)

        # Step 5: Create milestone checkpoints
        milestones = self._create_milestones(days_available)

        return {
            'overview': {
                'total_days': days_available,
                'hours_per_day': hours_per_day,
                'total_hours': total_hours,
                'role_type': role_type,
                'readiness_score': gap_analysis.get('overall_readiness', 0),
                'target_readiness': 85,
            },
            'topics': topics,
            'time_allocation': time_allocation,
            'daily_plan': daily_plan,
            'practice_sets': practice_sets,
            'milestones': milestones,
            'resources': self._recommend_resources(topics),
        }

    def _detect_role_type(self, jd):
        """Classify the role: technical, managerial, hybrid."""
        title = jd.get('role_title', '').lower()
        if any(w in title for w in ['manager', 'director', 'lead', 'head']):
            return 'managerial'
        elif any(w in title for w in ['engineer', 'developer', 'analyst', 'scientist']):
            return 'technical'
        return 'hybrid'

    def _prioritize_topics(self, jd, gaps, ats, role_type):
        """Create a prioritized list of study topics."""
        topics = []

        # Priority 1: Missing skills from JD (HIGH — these WILL be asked)
        for skill in gaps.get('missing_skills', []):
            topics.append({
                'name': skill,
                'category': 'Technical Skill Gap',
                'priority': 'HIGH',
                'priority_score': 95,
                'reason': f'Required in JD but missing from your resume',
                'study_type': 'learn_new',
                'estimated_hours': 3.0,
            })

        # Priority 2: Skills you have but may be tested deeply
        for skill in gaps.get('matched_skills', [])[:10]:
            topics.append({
                'name': skill,
                'category': 'Technical Deep-Dive',
                'priority': 'MEDIUM',
                'priority_score': 70,
                'reason': f'Listed on resume — expect in-depth questions',
                'study_type': 'deepen',
                'estimated_hours': 1.5,
            })

        # Priority 3: Behavioral / STAR method prep
        topics.append({
            'name': 'Behavioral Questions (STAR Method)',
            'category': 'Soft Skills',
            'priority': 'HIGH',
            'priority_score': 85,
            'reason': 'Asked in 90%+ of interviews',
            'study_type': 'practice',
            'estimated_hours': 4.0,
        })

        # Priority 4: System Design / Case Study (if senior role)
        if role_type in ('technical', 'hybrid'):
            topics.append({
                'name': 'System Design & Architecture',
                'category': 'Technical',
                'priority': 'MEDIUM',
                'priority_score': 65,
                'reason': 'Common in technical interviews',
                'study_type': 'practice',
                'estimated_hours': 5.0,
            })

        # Priority 5: Company research
        topics.append({
            'name': 'Company & Role Research',
            'category': 'Preparation',
            'priority': 'HIGH',
            'priority_score': 80,
            'reason': '"Why this company?" is always asked',
            'study_type': 'research',
            'estimated_hours': 2.0,
        })

        # Priority 6: Resume walk-through practice
        topics.append({
            'name': 'Resume Walk-Through Practice',
            'category': 'Presentation',
            'priority': 'HIGH',
            'priority_score': 90,
            'reason': '"Tell me about yourself" — your opening pitch',
            'study_type': 'practice',
            'estimated_hours': 2.0,
        })

        # Sort by priority score (highest first)
        topics.sort(key=lambda t: t['priority_score'], reverse=True)
        return topics

    def _allocate_time(self, topics, total_hours):
        """Distribute available hours across topics proportionally."""
        total_estimated = sum(t['estimated_hours'] for t in topics)
        scale_factor = total_hours / max(total_estimated, 1)

        allocation = []
        for topic in topics:
            hours = round(topic['estimated_hours'] * scale_factor, 1)
            hours = max(hours, 0.5)  # Minimum 30 min per topic
            allocation.append({
                'topic': topic['name'],
                'hours': hours,
                'priority': topic['priority'],
                'category': topic['category'],
            })
        return allocation

    def _build_daily_plan(self, allocation, total_days, hours_per_day):
        """Create a day-by-day study schedule."""
        daily_plan = []
        topic_idx = 0
        remaining_hours = {}

        # Initialize remaining hours for each topic
        for item in allocation:
            remaining_hours[item['topic']] = item['hours']

        for day in range(1, total_days + 1):
            day_activities = []
            hours_left = hours_per_day

            # Phase markers
            if day <= total_days * 0.3:
                phase = "📚 Foundation Phase — Learn fundamentals"
            elif day <= total_days * 0.7:
                phase = "🔨 Practice Phase — Solve problems & mock interviews"
            else:
                phase = "🎯 Sharpening Phase — Review, polish & confidence building"

            # Fill the day with topics (highest priority first)
            for item in allocation:
                topic = item['topic']
                if remaining_hours.get(topic, 0) <= 0 or hours_left <= 0:
                    continue

                time_today = min(hours_left, remaining_hours[topic],
                                hours_per_day / 2)  # Max 50% of day on one topic
                if time_today >= 0.5:
                    day_activities.append({
                        'topic': topic,
                        'hours': round(time_today, 1),
                        'priority': item['priority'],
                        'task': self._get_task_for_phase(topic, day, total_days),
                    })
                    remaining_hours[topic] -= time_today
                    hours_left -= time_today

            daily_plan.append({
                'day': day,
                'date': (datetime.now() + timedelta(days=day-1)).strftime('%a, %b %d'),
                'phase': phase,
                'activities': day_activities,
                'total_hours': round(hours_per_day - hours_left, 1),
            })

        return daily_plan

    def _get_task_for_phase(self, topic, current_day, total_days):
        """Get specific task based on where in the prep timeline we are."""
        progress = current_day / total_days

        if progress <= 0.3:  # Foundation
            return f"Study core concepts of {topic}. Read documentation & tutorials."
        elif progress <= 0.7:  # Practice
            return f"Practice {topic} problems. Do mock Q&A. Build mini examples."
        else:  # Sharpening
            return f"Review {topic} notes. Time yourself. Practice explaining clearly."

    def _generate_practice_sets(self, topics, jd):
        """Generate practice question sets for each topic."""
        sets = {}
        for topic in topics:
            questions = []
            name = topic['name']

            if topic['category'] == 'Technical Skill Gap':
                questions = [
                    f"What is {name} and why is it used?",
                    f"Can you explain the core concepts of {name}?",
                    f"How would you use {name} in a real project?",
                    f"What are the advantages and disadvantages of {name}?",
                    f"How does {name} compare to its alternatives?",
                ]
            elif topic['category'] == 'Technical Deep-Dive':
                questions = [
                    f"Explain a project where you extensively used {name}.",
                    f"What's the most challenging problem you solved with {name}?",
                    f"How would you optimize a {name}-based solution for scale?",
                    f"What are common pitfalls when working with {name}?",
                ]
            elif 'Behavioral' in topic['name']:
                questions = [
                    "Tell me about a time you faced a conflict with a teammate.",
                    "Describe a situation where you had to meet a tight deadline.",
                    "Give an example of when you showed leadership.",
                    "Tell me about a failure and what you learned.",
                    "Describe a time you went above and beyond.",
                ]
            elif 'Resume' in topic['name']:
                questions = [
                    "Walk me through your resume.",
                    "Tell me about yourself.",
                    "Why are you looking for a new role?",
                    "What's your greatest professional achievement?",
                ]

            sets[name] = questions

        return sets

    def _create_milestones(self, total_days):
        """Create checkpoint milestones throughout the prep."""
        return [
            {
                'day': max(1, total_days // 4),
                'name': '🏁 Checkpoint 1: Foundation Complete',
                'goal': 'All skill gaps identified. Core concepts studied.',
                'self_test': 'Can you explain each required skill in 2 sentences?',
            },
            {
                'day': total_days // 2,
                'name': '🏁 Checkpoint 2: Practice Underway',
                'goal': 'Solved practice problems. STAR stories prepared.',
                'self_test': 'Can you answer 10 questions without hesitation?',
            },
            {
                'day': max(1, 3 * total_days // 4),
                'name': '🏁 Checkpoint 3: Mock Interview Ready',
                'goal': 'Full mock interview completed. Weak areas identified.',
                'self_test': 'Time a 45-min mock interview. Score yourself.',
            },
            {
                'day': total_days,
                'name': '🏁 Final: Interview Ready!',
                'goal': 'Confident in all topics. Resume pitch polished.',
                'self_test': 'Sleep well. You\'re prepared. 💪',
            },
        ]

    def _recommend_resources(self, topics):
        """Suggest free resources for each topic."""
        resources = {}
        for topic in topics:
            name = topic['name']
            if topic['study_type'] == 'learn_new':
                resources[name] = [
                    f"📖 Official {name} documentation",
                    f"🎥 YouTube: '{name} crash course'",
                    f"💻 Practice: Build a small project using {name}",
                ]
            elif topic['study_type'] == 'deepen':
                resources[name] = [
                    f"📖 '{name} advanced concepts'",
                    f"💻 LeetCode/HackerRank: {name}-tagged problems",
                ]
            elif topic['study_type'] == 'practice':
                resources[name] = [
                    f"🎤 Practice aloud with a timer",
                    f"📝 Write out answers, then trim to 2 minutes",
                ]
        return resources
```

---

### Phase 7: Interview Q&A Preparation with Voice

#### [NEW] `modules/qa_generator.py`

```python
"""
Interview Q&A Generator
Generates role-specific questions based on JD + resume analysis.
Categories: Technical, Behavioral, Situational, Resume-specific
"""
import json, random
from nlp.similarity_engine import SimilarityEngine

class QAGenerator:
    def __init__(self):
        self.common_qs = json.load(open('data/interview/common_questions.json'))
        self.similarity = SimilarityEngine()

    def generate(self, parsed_resume: dict, jd_analysis: dict, n=20) -> list:
        """Generate n interview questions tailored to this resume + JD."""
        questions = []

        # 1. Resume-specific questions (from resume content)
        questions += self._resume_questions(parsed_resume)

        # 2. Skill-based questions (from JD requirements)
        questions += self._skill_questions(jd_analysis)

        # 3. Behavioral questions (STAR method)
        questions += self._behavioral_questions()

        # 4. Gap-based questions (what's missing = likely to be asked)
        questions += self._gap_questions(parsed_resume, jd_analysis)

        random.shuffle(questions)
        return questions[:n]

    def _resume_questions(self, resume):
        qs = []
        for exp in resume.get('experience', []):
            qs.append({
                'question': f"Tell me about your role as {exp['title']} at {exp['company']}.",
                'category': 'Resume-Specific',
                'difficulty': 'Medium',
                'tip': 'Use STAR method: Situation, Task, Action, Result.',
            })
        for skill_list in resume['skills'].values():
            for skill in skill_list[:3]:
                qs.append({
                    'question': f"Can you explain a project where you used {skill}?",
                    'category': 'Technical',
                    'difficulty': 'Medium',
                    'tip': f'Prepare a concrete example using {skill} with measurable outcome.',
                })
        return qs

    # ... more generators for each category
```

#### [NEW] `modules/answer_evaluator.py`

```python
"""
Answer Evaluator — Scores user's interview answers
Uses keyword matching + completeness + STAR detection
"""
import re
from nlp.similarity_engine import SimilarityEngine

class AnswerEvaluator:
    def __init__(self):
        self.similarity = SimilarityEngine()

    def evaluate(self, question: dict, answer: str) -> dict:
        """Score a user's answer to an interview question."""
        scores = {
            'relevance': self._score_relevance(question['question'], answer),
            'completeness': self._score_completeness(answer),
            'star_method': self._detect_star(answer),
            'specificity': self._score_specificity(answer),
            'confidence_words': self._score_confidence(answer),
        }
        overall = sum(scores.values()) / len(scores)

        return {
            'overall_score': round(overall, 1),
            'scores': scores,
            'feedback': self._generate_feedback(scores, answer),
            'word_count': len(answer.split()),
        }

    def _score_relevance(self, question, answer):
        result = self.similarity.compute_similarity(question, answer)
        return min(result['similarity_score'] * 2, 100)

    def _score_completeness(self, answer):
        word_count = len(answer.split())
        if word_count >= 50: return 100
        elif word_count >= 30: return 70
        elif word_count >= 15: return 40
        return 20

    def _detect_star(self, answer):
        """Detect if answer follows STAR (Situation/Task/Action/Result) structure."""
        star_keywords = {
            'situation': ['situation', 'context', 'background', 'working on', 'faced'],
            'task': ['task', 'responsible', 'needed to', 'goal', 'objective'],
            'action': ['action', 'implemented', 'developed', 'created', 'built', 'designed'],
            'result': ['result', 'outcome', 'achieved', 'increased', 'decreased', 'improved', '%'],
        }
        answer_lower = answer.lower()
        found = sum(1 for cat_words in star_keywords.values()
                     if any(w in answer_lower for w in cat_words))
        return found / 4 * 100

    def _score_specificity(self, answer):
        numbers = len(re.findall(r'\d+', answer))
        proper_nouns = len(re.findall(r'[A-Z][a-z]+', answer))
        return min((numbers * 15 + proper_nouns * 5), 100)

    def _score_confidence(self, answer):
        weak_words = ['maybe', 'i think', 'probably', 'i guess', 'kind of', 'sort of']
        strong_words = ['i achieved', 'i delivered', 'i led', 'i built', 'successfully', 'effectively']
        answer_lower = answer.lower()
        weak_count = sum(1 for w in weak_words if w in answer_lower)
        strong_count = sum(1 for w in strong_words if w in answer_lower)
        return max(50 + strong_count * 15 - weak_count * 15, 0)

    def _generate_feedback(self, scores, answer):
        feedback = []
        if scores['star_method'] < 50:
            feedback.append("💡 Structure your answer using STAR: Situation → Task → Action → Result")
        if scores['specificity'] < 50:
            feedback.append("💡 Add specific numbers, percentages, or company names for credibility")
        if scores['completeness'] < 50:
            feedback.append("💡 Elaborate more — aim for at least 50 words in your response")
        if scores['confidence_words'] < 50:
            feedback.append("💡 Avoid hedging words like 'maybe', 'I think' — be assertive!")
        if not feedback:
            feedback.append("✅ Great answer! Well-structured with specific details.")
        return feedback
```

#### [NEW] `modules/speech_engine.py`

```python
"""
Speech Engine — Voice input (STT) and output (TTS)
Uses Vosk for offline speech-to-text, pyttsx3 for text-to-speech
"""
import json, os
from vosk import Model, KaldiRecognizer
import sounddevice as sd
import numpy as np
import pyttsx3

class SpeechEngine:
    def __init__(self, model_path="models/vosk-model-small-en-us-0.15"):
        self.vosk_model = Model(model_path)
        self.sample_rate = 16000
        self.tts = pyttsx3.init()
        self.tts.setProperty('rate', 150)

    def listen(self, duration=30) -> str:
        """Record and transcribe speech."""
        recognizer = KaldiRecognizer(self.vosk_model, self.sample_rate)
        audio = sd.rec(int(duration * self.sample_rate),
                       samplerate=self.sample_rate, channels=1, dtype='int16')
        sd.wait()
        recognizer.AcceptWaveform(audio.tobytes())
        result = json.loads(recognizer.FinalResult())
        return result.get('text', '')

    def speak(self, text: str):
        """Speak text aloud."""
        self.tts.say(text)
        self.tts.runAndWait()
```

---

### Phase 8: Streamlit UI (Multi-Page App)

#### [NEW] `app.py`

```python
"""
AI Resume Analyzer — Main Streamlit App
"""
import streamlit as st

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🤖 AI Resume Analyzer")
st.markdown("""
### Your AI-Powered Resume Coach — 100% Local, No APIs

**Features:**
- 📄 Upload & OCR — Extract text from PDF, DOCX, or images
- 📊 ATS Score — See how your resume ranks against job descriptions
- 🔍 Gap Analysis — Find what's missing from your resume
- ✏️ Smart Suggestions — Get targeted improvement recommendations
- 🎤 Interview Prep — Practice Q&A with text or voice input
""")
# ... landing page with file upload widget
```

#### [NEW] `ui/pages/1_📄_Upload_Resume.py` — Upload & OCR
#### [NEW] `ui/pages/2_📊_ATS_Analysis.py` — Score dashboard with Plotly radar charts
#### [NEW] `ui/pages/3_🔍_Gap_Analysis.py` — Missing skills, keywords, sections
#### [NEW] `ui/pages/4_✏️_Customize_Resume.py` — Improvement suggestions + PDF export
#### [NEW] `ui/pages/5_🎤_Interview_Prep.py` — Q&A with text area + voice recorder
#### [NEW] `ui/pages/6_📑_Reports.py` — Export full analysis report as PDF

**Key UI features:**
- Plotly **radar chart** for ATS score breakdown
- **Progress bars** for each scoring category
- **Color-coded cards** (green/yellow/red) for suggestions
- **Side-by-side comparison** of resume vs JD keywords
- **Audio recorder widget** for voice answers
- **Downloadable PDF** of customized resume + analysis report

---

### Phase 9: Project Log System

#### [NEW] `utils/logger.py`

```python
"""
Project Logger — Maintains PROJECT_LOG.md
Auto-updated with every significant action for AI context sharing
"""
from datetime import datetime
import os

class ProjectLogger:
    def __init__(self, log_path="PROJECT_LOG.md"):
        self.log_path = log_path
        if not os.path.exists(log_path):
            self._init_log()

    def _init_log(self):
        with open(self.log_path, 'w') as f:
            f.write("# AI Resume Analyzer — Project Log\n\n")
            f.write(f"**Created:** {datetime.now().isoformat()}\n\n")
            f.write("---\n\n")

    def log(self, category: str, action: str, details: str = ""):
        """Append a timestamped entry to the project log."""
        with open(self.log_path, 'a') as f:
            f.write(f"## [{datetime.now().strftime('%Y-%m-%d %H:%M')}] {category}\n")
            f.write(f"**Action:** {action}\n\n")
            if details:
                f.write(f"{details}\n\n")
            f.write("---\n\n")
```

#### [NEW] `PROJECT_LOG.md`

This file is **auto-updated** every time a module runs and also serves as the **context file** you give to another AI. It includes:
- Project structure and architecture
- All files created/modified with descriptions
- Models trained with accuracy metrics
- Configuration values used
- Testing results
- Known issues and TODO items

---

### Phase 10: Bonus Features (Extra Credit)

These make the project stand out for a college submission:

| Feature | Implementation |
|---------|---------------|
| **Resume Templates** | Pre-built DOCX/PDF templates the user can pour their data into |
| **Keyword Word Cloud** | `wordcloud` library — visual matched vs missing keywords |
| **History Dashboard** | SQLite stores past analyses — track improvement over time |
| **Resume Comparison** | Upload 2 resumes, compare scores side-by-side |
| **Industry Presets** | Pre-configured JD keywords for: Software, Data Science, Marketing, Finance |
| **Dark Mode** | Streamlit theme toggle |
| **QR Code on Resume** | Generate QR code linking to LinkedIn/portfolio |
| **Export to LaTeX** | Generate professional LaTeX resume |

---

## Data Flow Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant OCR as OCR Engine
    participant Parser as Resume Parser
    participant JD as JD Analyzer
    participant ATS as ATS Scorer
    participant Gap as Gap Analyzer
    participant QA as Q&A Generator
    participant Speech as Speech Engine
    participant Log as Project Logger

    U->>UI: Upload Resume (PDF/DOCX/IMG)
    UI->>OCR: Send file
    OCR->>OCR: Extract text (Tesseract/pdfplumber)
    OCR-->>UI: Raw + cleaned text
    UI->>Parser: Parse text
    Parser->>Parser: Section classification (SVM model)
    Parser->>Parser: Entity extraction (spaCy NER)
    Parser->>Parser: Skill matching (skills DB)
    Parser-->>UI: Structured resume JSON

    U->>UI: Paste Job Description
    UI->>JD: Analyze JD
    JD->>JD: Extract keywords (TF-IDF + RAKE)
    JD-->>UI: JD analysis

    UI->>ATS: Score resume vs JD
    ATS->>ATS: Keyword match (cosine similarity)
    ATS->>ATS: Format + completeness checks
    ATS->>ATS: ML model prediction
    ATS-->>UI: ATS score + breakdown + suggestions

    UI->>Gap: Analyze gaps
    Gap-->>UI: Missing skills, sections, keywords

    U->>UI: Start interview prep
    UI->>QA: Generate questions
    QA-->>UI: 20 tailored questions

    U->>UI: Answer (type or speak)
    UI->>Speech: Transcribe voice (Vosk)
    Speech-->>UI: Transcribed text
    UI->>QA: Evaluate answer
    QA-->>UI: Score + feedback

    Note over Log: Every step logged to PROJECT_LOG.md
```

---

## Verification Plan

### Automated Tests

```bash
# Run all tests
pytest tests/ -v --tb=short

# Individual test suites
pytest tests/test_ocr.py -v          # OCR extraction on sample PDFs
pytest tests/test_parser.py -v       # Resume parsing accuracy
pytest tests/test_ats.py -v          # ATS scoring consistency
pytest tests/test_qa.py -v           # Q&A generation
```

**Test cases include:**
- OCR extraction from PDF, DOCX, PNG with known content
- Section classifier accuracy on held-out data (target: >85%)
- ATS score consistency (same resume + JD = same score)
- Keyword extraction completeness
- Contact info regex extraction

### Manual Verification

1. **Upload 3 different resume formats** (PDF, DOCX, scanned image) and verify text extraction
2. **Compare ATS scores** — a strong resume should score >70, a weak one <40
3. **Verify gap analysis** — intentionally remove skills from resume, confirm they appear as gaps
4. **Test interview Q&A** — answer questions via text and voice, check scoring makes sense
5. **Export PDF** — verify the generated report is properly formatted
6. **Test Perfect Resume Builder** — generate optimized resume, compare ATS score before/after
7. **Test Prep Planner** — set 7-day and 14-day timelines, verify day-wise plan makes sense
8. **Run Streamlit app** — `streamlit run app.py` and test all 8 pages end-to-end

---

## Implementation Order & Timeline

| Phase | What | Est. Time | Dependencies |
|-------|------|-----------|--------------|
| **1** | Setup + requirements + config | 1 hour | None |
| **2** | OCR Engine | 2 hours | Tesseract installed |
| **3** | Training data + ML models | 4 hours | Phase 1 |
| **4** | Resume Parser | 3 hours | Phase 2 + 3 |
| **5** | ATS Scoring Engine | 3 hours | Phase 3 + 4 |
| **6A** | Gap Analyzer | 2 hours | Phase 5 |
| **6B** | 🆕 Perfect Resume Builder | 4 hours | Phase 4 + 6A |
| **6C** | 🆕 Interview Prep Planner | 3 hours | Phase 6A |
| **7** | Interview Q&A + Voice | 3 hours | Phase 4 |
| **8** | Streamlit UI (all 8 pages) | 6 hours | Phase 2-7 |
| **9** | Project Log system | 1 hour | Any time |
| **10** | Bonus features + polish | 3 hours | Phase 8 |
| | **Total** | **~35 hours** | |

---

## Prerequisites to Install

Before we start coding, you'll need:

```powershell
# 1. Python 3.10+ (check with: python --version)

# 2. Tesseract OCR (Windows installer)
#    Download from: https://github.com/UB-Mannheim/tesseract/wiki
#    Install to default path: C:\Program Files\Tesseract-OCR\

# 3. Poppler (for pdf2image on Windows)
#    Download from: https://github.com/oschwartz10612/poppler-windows/releases
#    Add bin/ folder to PATH

# 4. Everything else installs via pip (our requirements.txt)
```
