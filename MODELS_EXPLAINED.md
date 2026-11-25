# AI Resume Analyzer — Models Explained

We are building **5 custom AI/ML models** from scratch. None of them call any external API — they all run locally on your machine. Here's a deep dive into each one.

---

## Overview — What Models Are We Building?

```mermaid
flowchart LR
    A["📄 Raw Resume Text"] --> M1["🧠 Model 1\nSection Classifier\n(SVM)"]
    M1 --> B["Structured Sections:\nEducation, Skills,\nExperience, etc."]

    C["📄 Resume Text\n+\n📋 Job Description"] --> M2["🧠 Model 2\nSimilarity Engine\n(TF-IDF + Cosine)"]
    M2 --> D["Match Score: 73%\nMatched Keywords ✅\nMissing Keywords ❌"]

    E["8 Resume Features"] --> M3["🧠 Model 3\nATS Scorer\n(Random Forest)"]
    M3 --> F["ATS Score: 72/100"]

    G["📋 Resume + JD"] --> M4["🧠 Model 4\nQ&A Generator\n(Template + NLP)"]
    M4 --> H["20 Interview\nQuestions"]

    I["User's Answer"] --> M5["🧠 Model 5\nAnswer Evaluator\n(Multi-metric Scorer)"]
    M5 --> J["Score: 78/100\nFeedback + Tips"]

    K["Resume Data\n+ JD + Gaps"] --> M6["🧠 Model 6\nPerfect Resume Builder\n(Template + NLP)"]
    M6 --> L["📄 Optimized\nResume PDF/DOCX"]

    N["Gaps + JD\n+ Available Days"] --> M7["🧠 Model 7\nInterview Prep Planner\n(Priority Scheduler)"]
    M7 --> O["📅 Day-wise\nStudy Roadmap"]
```

| # | Model | Algorithm | Input | Output | Training |
|---|-------|-----------|-------|--------|----------|
| 1 | Section Classifier | TF-IDF + Linear SVM | A text block | Label: `education`, `skills`, etc. | Supervised (labeled CSV) |
| 2 | Similarity Engine | TF-IDF + Cosine Similarity | Resume text + JD text | Match score (0-100%) + keyword lists | Unsupervised (no training needed) |
| 3 | ATS Scorer | Random Forest Regressor | 8 numeric features | ATS score (0-100) | Supervised (synthetic data) |
| 4 | Q&A Generator | Template-based + NLP | Parsed resume + JD | List of interview questions | Rule-based (no training) |
| 5 | Answer Evaluator | Multi-metric scoring | Question + user's answer | Score + feedback | Hybrid (rules + similarity) |
| 6 | Perfect Resume Builder | Template engine + NLP | Resume data + JD + gaps | Optimized PDF/DOCX resume | Rule-based (no training) |
| 7 | Interview Prep Planner | Priority scheduler + NLP | Gaps + JD + available days | Day-wise study roadmap | Rule-based (no training) |

---

## Model 1: Resume Section Classifier

### What Does It Do?
When you upload a resume, it's just a wall of text. This model reads each paragraph/block and classifies it into a **section label**:

```
Input:  "B.Tech in Computer Science, XYZ University, 2020-2024, CGPA 8.5"
Output: "education"  ✅

Input:  "Python, Java, React, SQL, Docker, Kubernetes, TensorFlow"
Output: "skills"  ✅

Input:  "Software Developer at Google, Jan 2023 - Present. Built microservices..."
Output: "experience"  ✅
```

### Why Do We Need It?
A resume is unstructured text. To analyze it (find skills, calculate ATS score, generate interview questions), we first need to know **which part is what**. This model gives the resume structure.

### How It Works — Step by Step

```mermaid
flowchart LR
    A["Raw Text Block"] --> B["TF-IDF\nVectorizer"]
    B --> C["Numeric Vector\n[0.12, 0.0, 0.34, ...]"]
    C --> D["Linear SVM\nClassifier"]
    D --> E["Label:\neducation"]
```

#### Step 1: TF-IDF Vectorization (Turn text into numbers)

Computers can't understand words directly — they need numbers. **TF-IDF** (Term Frequency–Inverse Document Frequency) converts text into a numeric vector.

**The Math:**

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

Where:

$$\text{TF}(t, d) = \frac{\text{Number of times term } t \text{ appears in document } d}{\text{Total terms in document } d}$$

$$\text{IDF}(t) = \log\left(\frac{\text{Total number of documents}}{\text{Number of documents containing } t}\right)$$

**Worked Example:**

Suppose we have 3 text blocks:
- Doc 1: `"Python Java SQL"` (skills)
- Doc 2: `"B.Tech University 2024"` (education)
- Doc 3: `"Developer at Google 2023"` (experience)

For the word **"Python"** in Doc 1:
- TF = 1/3 = 0.33 (appears once out of 3 words)
- IDF = log(3/1) = 1.10 (only 1 out of 3 docs has it)
- **TF-IDF = 0.33 × 1.10 = 0.36**

For the word **"at"** in Doc 3:
- TF = 1/4 = 0.25
- IDF = log(3/1) = 1.10
- But with `stop_words='english'`, common words like "at" are **removed** → TF-IDF = 0

> [!TIP]
> **Why TF-IDF and not just word count?** TF-IDF gives higher weight to words that are **distinctive** to a document. The word "the" appears everywhere (low IDF → low score), but "Python" only appears in skills sections (high IDF → high score). This makes classification much more accurate.

After TF-IDF, each text block becomes a **vector of numbers** like `[0.36, 0.0, 0.0, 0.41, ...]` with one number per unique word in the vocabulary.

#### Step 2: Linear SVM Classification (Draw a decision boundary)

**SVM** (Support Vector Machine) is a classification algorithm. Think of it as drawing the **best possible line** (or hyperplane) between different categories.

**Intuition with a simple picture:**

```
        Skills ●               ● Skills
                    ╱
        Skills ●   ╱   ▲ Education
                  ╱
                 ╱  ▲ Education
                ╱
               ╱      ▲ Education
              ╱
```

The SVM finds the line (╱) that **maximizes the gap** (margin) between the closest points of each class. Those closest points are called **support vectors**.

**The Math (simplified):**

The SVM solves this optimization:

$$\min_{w, b} \frac{1}{2} \|w\|^2 \quad \text{subject to} \quad y_i(w \cdot x_i + b) \geq 1 \; \forall i$$

Where:
- $w$ = weight vector (defines the boundary direction)
- $b$ = bias (shifts the boundary)
- $x_i$ = TF-IDF vector of training example $i$
- $y_i$ = label of training example $i$ (+1 or -1)

For **multi-class** (we have 9 labels), scikit-learn's `LinearSVC` uses **one-vs-rest**: it trains 9 separate binary classifiers (education vs. everything, skills vs. everything, etc.) and picks the one with the highest confidence.

> [!NOTE]
> **Why SVM and not deep learning?** For text classification with small datasets (500-1000 examples), SVM with TF-IDF **outperforms** neural networks. It's faster to train, doesn't need a GPU, and is highly interpretable — perfect for a college project.

#### Step 3: Training Data

We create a CSV file with ~500+ labeled examples:

```csv
text,label
"Dynamic software engineer with 5+ years of experience in full-stack development",summary
"Bachelor of Technology in Computer Science, GPA 3.8/4.0",education
"Led a team of 5 developers to build a microservices architecture",experience
"Python, JavaScript, React, Node.js, PostgreSQL, Docker, AWS",skills
"Built a real-time chat application using WebSocket and Redis",projects
"AWS Certified Solutions Architect – Associate",certifications
"Winner, Smart India Hackathon 2023",awards
"johndoe@email.com | +91 98765 43210 | linkedin.com/in/johndoe",contact
```

We'll create these by:
1. Writing ~50 examples per category by hand
2. Paraphrasing them to get more variety (e.g., change names, years, technologies)
3. Using `ngram_range=(1,2)` in TF-IDF so it learns **bigrams** too (e.g., "computer science", "machine learning")

---

## Model 2: TF-IDF Similarity Engine (Resume ↔ JD Matching)

### What Does It Do?
Compares your resume against the job description and tells you:
- **How similar** they are (0-100%)
- **Which keywords match** ✅
- **Which keywords are missing** from your resume ❌

```
Resume: "Python developer with experience in Django and REST APIs"
JD:     "Looking for Python developer skilled in Django, React, and AWS"

Output:
  Similarity: 62%
  Matched: python, developer, django ✅
  Missing: react, aws ❌
```

### How It Works

```mermaid
flowchart TD
    A["Resume Text"] --> C["TF-IDF\nVectorizer"]
    B["Job Description"] --> C
    C --> D["Resume Vector\n[0.3, 0.1, 0.4, ...]"]
    C --> E["JD Vector\n[0.2, 0.5, 0.3, ...]"]
    D --> F["Cosine\nSimilarity"]
    E --> F
    F --> G["Score: 62%"]
    D --> H["Compare\nElement-wise"]
    E --> H
    H --> I["Matched ✅\nMissing ❌"]
```

#### The Core Math: Cosine Similarity

Both the resume and JD are converted into TF-IDF vectors (same process as Model 1). Then we measure the **angle** between them:

$$\text{Cosine Similarity} = \frac{A \cdot B}{\|A\| \times \|B\|} = \frac{\sum_{i=1}^{n} A_i \times B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \times \sqrt{\sum_{i=1}^{n} B_i^2}}$$

**Worked Example:**

Suppose after TF-IDF, we have (simplified to 4 dimensions):

| Term | Resume (A) | JD (B) |
|------|-----------|--------|
| python | 0.5 | 0.4 |
| django | 0.4 | 0.3 |
| react | 0.0 | 0.5 |
| aws | 0.0 | 0.4 |

$$A \cdot B = (0.5 \times 0.4) + (0.4 \times 0.3) + (0.0 \times 0.5) + (0.0 \times 0.4) = 0.20 + 0.12 + 0 + 0 = 0.32$$

$$\|A\| = \sqrt{0.5^2 + 0.4^2 + 0^2 + 0^2} = \sqrt{0.41} = 0.640$$

$$\|B\| = \sqrt{0.4^2 + 0.3^2 + 0.5^2 + 0.4^2} = \sqrt{0.66} = 0.812$$

$$\text{Similarity} = \frac{0.32}{0.640 \times 0.812} = \frac{0.32}{0.520} = 0.615 \approx 62\%$$

**Finding missing keywords:** Any term where `JD score > 0.05` but `Resume score < 0.01` → it's important in the JD but missing from the resume.

> [!IMPORTANT]
> **This model requires NO training!** TF-IDF + Cosine Similarity is an **unsupervised** technique. It just computes similarity mathematically. This is still "AI" because it uses statistical NLP to understand which words matter most.

---

## Model 3: ATS Scoring Model (Random Forest)

### What Does It Do?
Takes **8 numeric features** extracted from the resume and predicts an **ATS-friendliness score** (0-100).

```
Input Features:
  keyword_overlap     = 0.62   (62% keywords match)
  section_completeness = 0.80  (4/5 required sections)
  has_quantification  = 1      (has numbers/metrics)
  action_verb_ratio   = 0.45   (45% bullets start with action verbs)
  format_score        = 0.90   (clean formatting)
  word_count_norm     = 0.55   (appropriate length)
  skill_match_ratio   = 0.50   (50% required skills found)
  experience_relevance = 0.70  (experience matches JD)

Output: ATS Score = 72/100  → Grade B (Good)
```

### How It Works — Random Forest

A **Random Forest** is an ensemble of many **Decision Trees** that vote together.

#### What's a Decision Tree?

```mermaid
flowchart TD
    A["keyword_overlap > 0.5?"] -->|Yes| B["section_completeness > 0.7?"]
    A -->|No| C["Score: 35"]
    B -->|Yes| D["has_quantification = 1?"]
    B -->|No| E["Score: 55"]
    D -->|Yes| F["Score: 82"]
    D -->|No| G["Score: 68"]
```

A single tree asks yes/no questions about the features and follows branches to reach a score. It's like a flowchart of decisions.

**Problem:** One tree can be inaccurate or overfit (memorize training data).

#### What's a Random Forest?

**Solution:** Train **100 different trees**, each on a slightly different random subset of the data, and **average their predictions**.

```mermaid
flowchart LR
    I["8 Features"] --> T1["🌲 Tree 1\nScore: 70"]
    I --> T2["🌲 Tree 2\nScore: 75"]
    I --> T3["🌲 Tree 3\nScore: 68"]
    I --> T4["🌲 Tree ...\nScore: ..."]
    I --> T5["🌲 Tree 100\nScore: 74"]
    T1 --> AVG["Average\n= 72"]
    T2 --> AVG
    T3 --> AVG
    T4 --> AVG
    T5 --> AVG
    AVG --> OUT["ATS Score: 72"]
```

**The Math:**

For a forest of $T$ trees:

$$\hat{y} = \frac{1}{T} \sum_{t=1}^{T} h_t(x)$$

Where $h_t(x)$ is the prediction of tree $t$ for input $x$.

Each tree is trained on a **bootstrap sample** (random sample with replacement) and at each split considers only a random subset of features ($\sqrt{p}$ features out of $p$ total). This randomness prevents overfitting.

#### How Do We Train It Without Real Data?

We generate **synthetic training data** that simulates realistic relationships:

```python
# Example: keyword_overlap strongly affects ATS score
weights = [35, 15, 10, 8, 12, 5, 10, 5]  # importance weights
target_score = sum(feature_i * weight_i) + random_noise
```

This means:
- keyword_overlap (weight=35) matters most
- section_completeness (weight=15) is second
- format_score (weight=12) is third
- etc.

We generate 1000 such examples, train the Random Forest on them, and it learns these relationships. When given a new resume's features, it predicts the score.

> [!NOTE]
> **Why synthetic data?** There's no public dataset of "resume → ATS score" pairs. By generating data with known relationships, we control what the model learns. For a college project, this is a valid and common approach. You can improve it later by collecting real feedback from users.

---

## Model 4: Interview Q&A Generator

### What Does It Do?
Generates **personalized interview questions** based on:
- The job description (what they'll ask about)
- Your resume (what you claimed)
- Your skill gaps (where they'll probe)

### How It Works

This is a **rule-based + NLP hybrid** (not a trained ML model, but still AI):

```mermaid
flowchart TD
    A["Parsed Resume"] --> B["Extract:\n- Skills mentioned\n- Job titles\n- Projects\n- Gaps"]
    C["JD Analysis"] --> D["Extract:\n- Required skills\n- Role expectations\n- Key responsibilities"]
    B --> E["Template Engine"]
    D --> E
    F["Question Bank\n200+ templates"] --> E
    E --> G["20 Personalized\nQuestions"]

    style E fill:#4CAF50,color:white
```

#### Question Generation Logic:

```python
# 1. Resume-specific (from your experience)
f"Tell me about your role as {title} at {company}."
f"What was your biggest achievement at {company}?"

# 2. Skill-based (from JD requirements)
f"Can you explain how you've used {skill} in a real project?"
f"What's the difference between {skill_a} and {skill_b}?"

# 3. Gap-based (skills in JD but NOT in resume — likely to be tested!)
f"The role requires {missing_skill}. What's your experience with it?"
f"How would you approach learning {missing_skill} quickly?"

# 4. Behavioral (STAR method)
"Tell me about a time you faced a tight deadline."
"Describe a situation where you disagreed with your team."

# 5. Situational (role-specific scenarios)
f"As a {role}, how would you handle {scenario}?"
```

> [!TIP]
> The gap-based questions are the **most valuable** — interviewers almost always probe areas where your resume is weak. By preparing for these, you get a huge advantage.

---

## Model 5: Answer Evaluator (Multi-Metric Scorer)

### What Does It Do?
When you answer an interview question (by typing or speaking), this model **scores your answer** on 5 dimensions and gives feedback.

### The 5 Scoring Dimensions:

```mermaid
flowchart LR
    A["User's Answer"] --> B["🎯 Relevance\n(Cosine Similarity)"]
    A --> C["📏 Completeness\n(Word Count)"]
    A --> D["⭐ STAR Method\n(Keyword Detection)"]
    A --> E["🔢 Specificity\n(Numbers + Names)"]
    A --> F["💪 Confidence\n(Language Tone)"]
    B --> G["Overall Score\n= Average of 5"]
    C --> G
    D --> G
    E --> G
    F --> G
```

#### Dimension 1: Relevance (0-100)
**How it works:** Uses **Model 2** (TF-IDF + Cosine Similarity) to compare the question with the answer. If you answered a question about Python but talked about cooking, relevance = low.

$$\text{Relevance} = \min(\text{cosine\_similarity}(\text{question}, \text{answer}) \times 200, \; 100)$$

#### Dimension 2: Completeness (0-100)
**How it works:** Checks answer length.

| Word Count | Score |
|-----------|-------|
| ≥ 50 words | 100 |
| 30-49 words | 70 |
| 15-29 words | 40 |
| < 15 words | 20 |

#### Dimension 3: STAR Method Detection (0-100)
**How it works:** Checks if the answer follows the **STAR** structure by looking for keywords from each category:

| STAR Component | Keywords Detected |
|---------------|-------------------|
| **S**ituation | "situation", "context", "background", "working on" |
| **T**ask | "task", "responsible", "needed to", "goal" |
| **A**ction | "implemented", "developed", "built", "designed" |
| **R**esult | "result", "achieved", "increased by", "improved", "%" |

$$\text{STAR Score} = \frac{\text{components found}}{4} \times 100$$

If your answer hits all 4 components → 100. If only 2 → 50.

#### Dimension 4: Specificity (0-100)
**How it works:** Counts concrete details — **numbers** and **proper nouns** (names of companies, technologies, etc.).

$$\text{Specificity} = \min(\text{number\_count} \times 15 + \text{proper\_noun\_count} \times 5, \; 100)$$

"I improved performance" → Specificity: 10 ❌
"I improved API response time by 40% at Google using Redis caching" → Specificity: 85 ✅

#### Dimension 5: Confidence Language (0-100)

| Weak Words (−15 each) | Strong Words (+15 each) |
|----------------------|------------------------|
| "maybe", "I think" | "I achieved", "I delivered" |
| "probably", "I guess" | "I led", "I built" |
| "kind of", "sort of" | "successfully", "effectively" |

$$\text{Confidence} = \max(50 + \text{strong} \times 15 - \text{weak} \times 15, \; 0)$$

#### Final Score:

$$\text{Overall} = \frac{\text{Relevance} + \text{Completeness} + \text{STAR} + \text{Specificity} + \text{Confidence}}{5}$$

---

## Summary — Why These Models Work for a College Project

| Concern | Answer |
|---------|--------|
| **"Is this real AI?"** | Yes! TF-IDF, SVM, Random Forest, and Cosine Similarity are core ML/NLP techniques used in industry. |
| **"Don't we need deep learning?"** | No. For structured tasks with small data, classical ML **outperforms** deep learning. Even Google's production ATS systems use similar techniques. |
| **"No GPU needed?"** | Correct. All models train in seconds on a regular laptop CPU. |
| **"Is this original?"** | Yes. You're training models on your own data, building your own feature engineering pipeline, and combining 5 models into one system. That's real ML engineering. |
| **"Can we explain it in a viva?"** | Absolutely. Every model here has clear, explainable math — no black-box neural networks. You can draw the SVM boundary, explain TF-IDF weights, and show the decision tree. |

---

## How Models Connect — Full Pipeline

```mermaid
flowchart TD
    subgraph INPUT ["📥 Input"]
        R["Resume (PDF/DOCX/IMG)"]
        J["Job Description (text)"]
    end

    subgraph OCR ["🔍 Pre-processing"]
        O["Tesseract OCR\n+ pdfplumber"]
    end

    subgraph MODELS ["🧠 Our 5 Custom Models"]
        M1["Model 1: Section Classifier\n(TF-IDF + SVM)"]
        M2["Model 2: Similarity Engine\n(TF-IDF + Cosine)"]
        M3["Model 3: ATS Scorer\n(Random Forest)"]
        M4["Model 4: Q&A Generator\n(Template + NLP)"]
        M5["Model 5: Answer Evaluator\n(Multi-metric)"]
    end

    subgraph OUTPUT ["📊 Output"]
        S["Structured Resume JSON"]
        ATS["ATS Score: 72/100"]
        GAP["Gap Report:\nMissing Skills ❌"]
        QA["20 Interview Questions"]
        FB["Answer Feedback:\nScore + Tips"]
    end

    R --> O --> M1 --> S
    S --> M3
    J --> M2
    S --> M2
    M2 --> M3 --> ATS
    M2 --> GAP
    S --> M4
    J --> M4
    M4 --> QA
    QA --> M5 --> FB
```


---

## Model 6: 🆕 Perfect Resume Builder

### What Does It Do?
Takes your **existing resume data** + the **job description** + the **gap analysis** and auto-generates an **optimized, ATS-perfect resume** as a downloadable PDF and DOCX.

```
Input:
  Your resume: "Worked on backend services at XYZ Corp"
  JD requires: Python, AWS, microservices, REST APIs
  Your skills: Python, Django (but NOT AWS, NOT microservices)

Output (Perfect Resume):
  ✅ Summary rewritten: "Results-driven Backend Developer with 2+ years in Python, Django, and REST APIs..."
  ✅ Skills reordered: Python, Django, REST APIs listed FIRST (matches JD priority)
  ✅ Bullet improved: "Developed scalable backend services at XYZ Corp" (replaced "Worked on")
  ✅ Gap flagged: "⚠️ Consider learning: AWS, microservices"
  ✅ Section order: Summary → Skills → Projects → Experience (optimized for entry-level)
  📄 Download: perfect_resume.pdf + perfect_resume.docx
```

### How It Works — The 5-Step Pipeline

```mermaid
flowchart TD
    A["Your Parsed Resume\n(structured JSON)"] --> E["Step 1:\nGenerate Tailored Summary"]
    B["Job Description\nAnalysis"] --> E
    C["Gap Analysis\n(missing skills)"] --> E

    E --> F["Step 2:\nOptimize Skills Order"]
    F --> G["Step 3:\nEnhance Experience Bullets"]
    G --> H["Step 4:\nOptimal Section Ordering"]
    H --> I["Step 5:\nGenerate PDF + DOCX"]

    I --> J["📄 perfect_resume.pdf"]
    I --> K["📄 perfect_resume.docx"]
    I --> L["📊 Improvements Report:\n• 5 weak verbs replaced\n• Skills reordered\n• Est. new ATS: 82/100"]
```

#### Step 1: Generate Tailored Professional Summary

The builder doesn't use AI text generation — it uses **template filling with your real data**:

```
Template: "Results-driven {role_title} with {years}+ years of experience in
           {top_skills}. Proven track record in {jd_keywords} with a focus
           on delivering measurable business impact."

Your data:  role = "Backend Developer", years = 2,
            top_skills = "Python, Django, SQL",
            jd_keywords = "REST APIs, cloud services, agile"

Result: "Results-driven Backend Developer with 2+ years of experience in
         Python, Django, SQL. Proven track record in REST APIs, cloud
         services, agile with a focus on delivering measurable business impact."
```

Multiple templates are generated and the one with the **highest keyword overlap** with the JD is selected (using our TF-IDF similarity engine).

#### Step 2: Optimize Skills Ordering

Skills are reordered so that **JD-matching skills appear first** (ATS systems often scan top-to-bottom):

```
Before: Python, HTML, CSS, Django, Git, SQL
JD wants: Django, Python, AWS, SQL, Docker

After:  Django, Python, SQL, HTML, CSS, Git
        ⚠️ Suggested to learn: AWS, Docker
```

#### Step 3: Enhance Experience Bullets

| Before (Weak) | After (Strong) | What Changed |
|--------------|----------------|-------------|
| Worked on backend services | **Developed** backend services | Weak verb → power verb |
| Helped with database queries | **Optimized** database queries | Weak verb → power verb |
| Made a dashboard | **Engineered** an analytics dashboard | Weak verb → power verb |
| Fixed bugs in the app | **Resolved** 50+ production bugs, reducing downtime by 30% | Added metrics prompt |

#### Step 4: Optimal Section Order

The order depends on your **experience level** (detected from JD title):

| Role Level | Optimal Order |
|-----------|---------------|
| Entry-level / Student | Summary → **Skills** → **Projects** → Experience → Education |
| Mid-level (3-7 years) | Summary → Experience → Skills → Projects → Education |
| Senior / Lead | Summary → **Experience** → Skills → Education → Certifications |

> [!IMPORTANT]
> **The Perfect Resume Builder is HONEST** — it never fabricates experience, invents skills you don't have, or adds fake metrics. It:
> - Rewords YOUR bullets with stronger verbs
> - Reorders YOUR skills to match JD priority
> - Flags where YOU need to add real numbers
> - Marks missing skills as "suggested to learn" (not claimed)

---

## Model 7: 🆕 Interview Preparation Planner

### What Does It Do?
Creates a **personalized, day-by-day study roadmap** to prepare for your interview. You tell it how many days you have, and it builds a prioritized plan.

```
Input:
  Days available: 14
  Hours per day: 3
  Missing skills: AWS, Docker, Kubernetes
  Matched skills: Python, Django, SQL
  Role: Backend Developer

Output:
  📅 14-day plan with 3 phases:
  
  Days 1-4:  📚 Foundation — Study AWS & Docker basics
  Days 5-10: 🔨 Practice — Solve problems, mock interviews
  Days 11-14: 🎯 Sharpening — Review, polish, confidence
  
  + 4 milestone checkpoints
  + Practice questions per topic
  + Free resource recommendations
```

### How It Works — The 5-Step Pipeline

```mermaid
flowchart TD
    A["Gap Analysis\n(missing skills)"] --> C["Step 1:\nPrioritize Topics"]
    B["JD Analysis\n(requirements)"] --> C

    C --> D["Step 2:\nAllocate Time\n(hours per topic)"]
    D --> E["Step 3:\nBuild Daily Schedule"]
    E --> F["Step 4:\nGenerate Practice Qs"]
    F --> G["Step 5:\nSet Milestones"]

    G --> H["📅 Complete\nPrep Roadmap"]

    style C fill:#FF6B6B,color:white
    style E fill:#4ECDC4,color:white
    style G fill:#45B7D1,color:white
```

#### Step 1: Topic Prioritization

Topics are scored and ranked by how **likely they are to be asked** and how **weak you are** in them:

| Topic | Priority Score | Why |
|-------|---------------|-----|
| Resume Walk-Through | 95 | "Tell me about yourself" is asked in 100% of interviews |
| Missing Skills (AWS, Docker) | 90 | Required in JD but missing from resume — WILL be probed |
| Behavioral (STAR) | 85 | Asked in 90%+ of interviews |
| Company Research | 80 | "Why this company?" is always asked |
| Matched Skills (Python deep-dive) | 70 | On your resume — expect follow-up questions |
| System Design | 65 | Common in technical interviews |

**Priority Score Formula:**

$$\text{Score} = \text{base\_weight} + \text{gap\_penalty} + \text{frequency\_bonus}$$

Where:
- `base_weight` = how important this category is generally
- `gap_penalty` = +20 if it's a skill gap (you'll be tested harder)
- `frequency_bonus` = how often this appears in interviews for this role type

#### Step 2: Time Allocation

Available hours are distributed **proportionally** to estimated study time, scaled to fit your schedule:

```
Total available: 14 days × 3 hours = 42 hours

Topic                  | Estimated | Scaled (to 42h) |
AWS (new skill)        | 3.0h      | 5.6h            |
Docker (new skill)     | 3.0h      | 5.6h            |
Behavioral/STAR        | 4.0h      | 7.5h            |
System Design          | 5.0h      | 9.4h            |
Python deep-dive       | 1.5h      | 2.8h            |
Company Research       | 2.0h      | 3.8h            |
Resume Walk-Through    | 2.0h      | 3.8h            |
...                    |           |                  |
```

$$\text{Scaled Hours}_i = \text{Estimated}_i \times \frac{\text{Total Available}}{\sum \text{All Estimated}}$$

#### Step 3: The 3-Phase Daily Schedule

The plan follows a proven study structure:

```mermaid
flowchart LR
    A["📚 Phase 1\nFoundation\n(Days 1-4)"] --> B["🔨 Phase 2\nPractice\n(Days 5-10)"]
    B --> C["🎯 Phase 3\nSharpening\n(Days 11-14)"]

    A1["Learn core concepts\nRead docs & tutorials\nWatch crash courses"] --> A
    B1["Solve practice problems\nDo mock Q&A sessions\nBuild mini projects"] --> B
    C1["Review all notes\nTime yourself\nFull mock interviews\nPolish weak areas"] --> C
```

**Example: Day 5 of a 14-day plan**

| Time | Topic | Activity |
|------|-------|----------|
| 0:00 - 1:00 | AWS | Practice AWS problems. Set up a free-tier EC2 instance. |
| 1:00 - 1:45 | Behavioral | Write out 3 STAR stories. Practice speaking them aloud. |
| 1:45 - 2:30 | Python Deep-Dive | Solve 3 LeetCode medium Python problems. |
| 2:30 - 3:00 | Resume Walk-Through | Practice your 2-minute pitch. Time yourself. |

#### Step 4: Milestone Checkpoints

| Day | Milestone | Self-Test |
|-----|-----------|-----------|
| Day 4 | 🏁 Foundation Complete | Can you explain each required skill in 2 sentences? |
| Day 7 | 🏁 Practice Underway | Can you answer 10 questions without hesitation? |
| Day 11 | 🏁 Mock Interview Ready | Complete a timed 45-min mock interview |
| Day 14 | 🏁 Interview Ready! | Sleep well. You're prepared. 💪 |

---

## Updated Full Pipeline — All 7 Models Connected

```mermaid
flowchart TD
    subgraph INPUT ["📥 Input"]
        R["Resume (PDF/DOCX/IMG)"]
        J["Job Description (text)"]
        T["Days Available (number)"]
    end

    subgraph OCR ["🔍 Pre-processing"]
        O["Tesseract OCR\n+ pdfplumber"]
    end

    subgraph MODELS ["🧠 Our 7 Custom Models"]
        M1["Model 1: Section Classifier\n(TF-IDF + SVM)"]
        M2["Model 2: Similarity Engine\n(TF-IDF + Cosine)"]
        M3["Model 3: ATS Scorer\n(Random Forest)"]
        M4["Model 4: Q&A Generator\n(Template + NLP)"]
        M5["Model 5: Answer Evaluator\n(Multi-metric)"]
        M6["Model 6: Perfect Resume Builder\n(Template + NLP)"]
        M7["Model 7: Interview Prep Planner\n(Priority Scheduler)"]
    end

    subgraph OUTPUT ["📊 Output"]
        S["Structured Resume JSON"]
        ATS["ATS Score: 72/100"]
        GAP["Gap Report"]
        PR["📄 Perfect Resume\n(PDF + DOCX)"]
        QA["20 Interview Questions"]
        FB["Answer Score + Feedback"]
        PLAN["📅 Day-wise\nPrep Roadmap"]
    end

    R --> O --> M1 --> S
    S --> M3
    J --> M2
    S --> M2
    M2 --> M3 --> ATS
    M2 --> GAP

    S --> M6
    J --> M6
    GAP --> M6
    M6 --> PR

    S --> M4
    J --> M4
    M4 --> QA
    QA --> M5 --> FB

    GAP --> M7
    J --> M7
    T --> M7
    M7 --> PLAN
```
