&#x20;\<div align="center">

# Resume Matcher AI

### Intelligent Resume–Job Matching | Machine Learning | Data Engineering

\<a href="[https://readme-typing-svg.demolab.com](https://readme-typing-svg.demolab.com)">
&#x20; \<img src="[https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=21&duration=2800&pause=900&color=36BCF7&center=true&vCenter=true&width=800&lines=Turning+Resumes+Into+Structured+Data;Extracting+Skills+With+NLP;Building+Explainable+Matching+Systems;Combining+Data+Engineering+%26+Machine+Learning](https://readme-typing-svg.demolab.com?font=JetBrains+Mono\&weight=600\&size=21\&duration=2800\&pause=900\&color=36BCF7\&center=true\&vCenter=true\&width=800\&lines=Turning+Resumes+Into+Structured+Data;Extracting+Skills+With+NLP;Building+Explainable+Matching+Systems;Combining+Data+Engineering+%26+Machine+Learning)" alt="Animated typing banner" />
\</a>

\<br/>

\<a href="[https://github.com/Chaman4211/resume-matcher-ai](https://github.com/Chaman4211/resume-matcher-ai)">
&#x20; \<img src="[https://img.shields.io/badge/Project-Resume%20Matcher%20AI-2563EB?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/Project-Resume%20Matcher%20AI-2563EB?style=for-the-badge\&logo=github\&logoColor=white)" />
\</a>
\<img src="[https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" />
\<img src="[https://img.shields.io/badge/Status-In%20Development-F59E0B?style=for-the-badge&logo=gitbook&logoColor=white](https://img.shields.io/badge/Status-In%20Development-F59E0B?style=for-the-badge\&logo=gitbook\&logoColor=white)" />

\<br/>\<br/>

[Overview](#about-the-project) · [Dataset](#dataset) · [Architecture](#architecture) · [Matching Engine](#hybrid-matching-engine) · [Evaluation](#evaluation) · [FastAPI](#fastapi-backend) · [Installation](#getting-started) · [Testing](#testing) · [Roadmap](#development-roadmap)

\</div>

---

## About the Project

**Resume Matcher AI** is a machine learning project focused on understanding the relationship between candidate resumes and job descriptions.

The objective is to develop an intelligent matching pipeline that processes unstructured resume information, extracts and normalizes relevant skills, engineers meaningful features, and estimates how well a candidate aligns with a job opportunity.

The project combines practical data engineering with machine learning development, emphasizing:

- Reliable data processing and validation.
- Resume skill extraction and normalization.
- Candidate–job feature engineering.
- Explainable matching scores.
- Reproducible evaluation.
- Responsible use of AI in recruitment.

### Key Objectives

- Build reliable data processing pipelines for resumes and job descriptions.
- Extract and normalize technical and professional skills.
- Engineer candidate–job matching features.
- Develop machine learning models for fit classification.
- Evaluate ranking and classification performance.
- Investigate fairness and potential bias in recruitment predictions.
- Expose matching functionality through a FastAPI backend.

---

## Dataset

### 1. Primary Dataset — Hugging Face

**Dataset:** [med2425/resume-job-fit-merged-v1](https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1)

The primary data source contains resume–job-description pairs with three matching categories.

\<div align="center">

| Dataset Split |    Records |
| :-----------: | ---------: |
|    Training   | **80,017** |
|    Testing    | **13,716** |
|   **Total**   | **93,733** |

\</div>

#### Classification Labels

| Label         | Meaning                                              |
| ------------- | ---------------------------------------------------- |
| Good Fit      | Strong alignment between resume and job requirements |
| Potential Fit | Partial alignment with job requirements              |
| No Fit        | Limited alignment with job requirements              |

#### Dataset Characteristics

- Resume and job-description text.
- Resume and job domains.
- Three-class matching labels.
- Parquet-based storage.
- Separate training and testing splits.

#### Data Quality and Limitations

Transparency about the dataset is important:

- Training data includes generated smart pairs derived from publicly sourced datasets.
- Test examples are synthetically generated.
- Labels were produced using an AI model, not verified recruitment outcomes.
- Training and testing splits share some exact resume texts.
- The dataset does not specify a license in its Hugging Face metadata.

Evaluation must therefore consider potential data leakage, class imbalance, and limitations of AI-generated labels.

The dataset should not be treated as evidence of actual hiring decisions. Original dataset licenses must be checked before redistribution or commercial use.

### 2. Secondary Dataset — Deterministic Synthetic Generator

A separate generator implements structured recruitment-data requirements.

\<div align="center">

|        Entity        | Generated Records |
| :------------------: | ----------------: |
|  Candidate Profiles  |           **300** |
|     Job Postings     |            **60** |
| Application Outcomes |         **1,200** |

\</div>

Generated files:

```text
data/synthetic/
├── candidates.jsonl
├── jobs.jsonl
└── outcomes.jsonl
```

**Candidate attributes**

- Candidate ID
- City
- Years of experience
- Raw skills
- Resume text

**Job attributes**

- Job ID
- Job title
- Required skills
- Preferred skills
- Creation timestamp

**Application attributes**

- Candidate ID
- Job ID
- Application timestamp
- Shortlisting outcome (0/1)

#### Reproducibility

The generator uses a fixed random seed:

```python
from matcher.data_gen import generate_dataset

dataset = generate_dataset(seed=42)
```

It supports:

- Reproducible output across repeated runs.
- Mixed-case skill names.
- Skill aliases such as `Node.js` and `NodeJS`.
- Sparse skill profiles.
- Fresh-graduate profiles.
- Application timestamps spanning six months.
- Deterministic JSONL serialization.

Generate the dataset:

```bash
.venv/bin/python -m matcher.data_gen
```

---

## Architecture

The project is being developed in stages.

```text
                  RESUME MATCHER AI
                          |
              +-----------+-----------+
              |                       |
        Resume Dataset           Job Dataset
              |                       |
              +-----------+-----------+
                          |
                  Data Processing
                          |
                    Resume Parsing
                          |
                   Skill Extraction
                          |
                  Skill Normalization
                          |
                 Feature Engineering
                          |
                  Hybrid Matching
                          |
                  ML Classification
                          |
                   Model Evaluation
                          |
                 Explainable Results
                          |
                    FastAPI API
```

### Skill Taxonomy and Normalization

The project includes a taxonomy-based skill extraction module that identifies skills in resume and job-description text and maps aliases to canonical skill names.

**Current implementation:**

- 74 canonical skills.
- 138 skill aliases.
- Coverage across Machine Learning, Data Engineering, Backend, Frontend, and DevOps.
- Punctuation-aware matching for `C++`, `C#`, and `.NET`.
- Longest-match-first handling for overlapping aliases.
- Case-insensitive matching and duplicate handling.
- Alphabetically sorted, unique canonical skill results.
- Protection against common false positives such as `Go` inside `Google` and `R` inside `React`.

**Example:**

```python
from matcher.taxonomy.normalizer import extract_skills

result = extract_skills(
    "Python, PyTorch, Docker, PostgreSQL and C++"
)

print(result["canonical_skills"])
print(result["matched_aliases"])
```

**Example output:**

```text
['cpp', 'docker', 'postgresql', 'pytorch', 'python']
['C++', 'Docker', 'PostgreSQL', 'PyTorch', 'Python']
```

The taxonomy is maintained in:

```text
data/taxonomy.json
```

Implementation:

```text
src/matcher/taxonomy/normalizer.py
```

---

## Hybrid Matching Engine

The Week 3 matching implementation combines skill-based matching, text similarity, and experience alignment.

Implementation:

```text
src/matcher/ranking/hybrid_matcher.py
```

Configuration:

```text
configs/hybrid_matcher.json
```

### Scoring Formula

The final score uses four configurable components:

[
S = (0.55M + 0.20P + 0.15T + 0.10E)\times100
]

Where:

| Component                | Weight | Description                        |
| ------------------------ | -----: | ---------------------------------- |
| Mandatory skill coverage |   0.55 | Coverage of required skills        |
| Preferred skill coverage |   0.20 | Coverage of preferred skills       |
| Text similarity          |   0.15 | TF-IDF cosine similarity           |
| Experience alignment     |   0.10 | Alignment with required experience |

All component values are normalized between 0 and 1 before weighted aggregation.

### Mandatory Skill Guardrail

The matcher applies an additional constraint:

- Minimum mandatory skill coverage: **50%**
- If mandatory coverage is below 50%, the final score is capped at **55**.

This prevents a high text-similarity or preferred-skill score from hiding insufficient mandatory skill coverage.

### Explainability

The matcher returns:

- Final matching score.
- Mandatory skill coverage.
- Preferred skill coverage.
- Text similarity.
- Experience alignment.
- Matched required skills.
- Missing required skills.
- Matched preferred skills.
- Component score breakdown.

The implementation also validates configuration values and matching inputs to prevent invalid scores and malformed data.

---

## Evaluation

Evaluation is separated into two different objectives:

1. Classification evaluation using the primary Hugging Face dataset.
2. Ranking evaluation using a dedicated synthetic golden benchmark.

### 1. Classification Evaluation

Because the primary dataset has an imbalanced label distribution, evaluation will include:

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Per-class performance.
- Confusion matrix.
- Leakage-aware validation.

The objective is to evaluate how well the system distinguishes different fit categories rather than optimizing accuracy alone.

### 2. Hybrid Ranking Benchmark — Week 3

A dedicated synthetic benchmark compares the keyword baseline against the hybrid matching implementation.

**Benchmark composition**

| Property            | Value |
| ------------------- | ----: |
| Candidate–job pairs |   120 |
| Job queries         |    12 |
| Role families       |     4 |
| Pairs per job       |    10 |
| Hard negatives      |    24 |

The benchmark covers:

- AI/ML
- Backend
- Frontend
- Data Engineering

#### Ranking Results

| Method            | Precision\@5 | NDCG\@10 |
| ----------------- | -----------: | -------: |
| Keyword baseline  |       1.0000 |   1.0000 |
| Hybrid matcher    |       1.0000 |   0.9959 |
| Hybrid − baseline |      +0.0000 |  -0.0041 |

**Metric methodology**

- Precision\@5 treats relevance labels of 2 and 3 as relevant.
- NDCG\@10 uses graded relevance labels from 0 to 3.
- NDCG gain is calculated as (2^{relevance}-1).
- Both metrics are macro-averaged across 12 job queries.

#### Results by Role Family

| Role Family      | Baseline NDCG\@10 | Hybrid NDCG\@10 |
| ---------------- | ----------------: | --------------: |
| AI/ML            |            1.0000 |          1.0000 |
| Backend          |            1.0000 |          1.0000 |
| Data Engineering |            1.0000 |          1.0000 |
| Frontend         |            1.0000 |          0.9837 |

#### Benchmark Limitations

These results must be interpreted carefully:

- Resumes and job descriptions are synthetic.
- Relevance labels are rule-assigned, not independently human-reviewed.
- Labels are primarily constructed from mandatory-skill coverage, which is also the keyword baseline signal.
- This creates circularity and favors the keyword baseline by construction.
- Hybrid ranking differences reflect the prescribed combination of features on constructed examples, not independently validated hiring quality.
- Generic resume project statements do not establish independently verified project experience.
- The benchmark does not establish real-world recruitment effectiveness.

The results demonstrate the behavior of the implemented ranking methods on a controlled synthetic dataset. They should not be interpreted as evidence of actual hiring performance.

#### Reproducing the Ranking Evaluation

Build the benchmark:

```bash
.venv/bin/python scripts/build_golden_eval.py
```

Run the evaluation:

```bash
.venv/bin/python scripts/evaluate_hybrid_matcher.py
```

Detailed results:

```text
data/evaluation/
├── golden_eval.jsonl
├── golden_eval_metadata.json
└── results.json
```

---

## FastAPI Backend

The project exposes the hybrid matching engine through a REST API built with **FastAPI** and **Pydantic v2**.

### API Features

- REST endpoint for resume-to-job matching.
- Pydantic request and response validation.
- HTTP 422 responses for invalid input.
- Resume text size validation.
- Combined required and preferred skill limit.
- Unique request IDs.
- Matching score and latency in the response.
- Health-check endpoint.
- Interactive Swagger documentation.
- Application lifespan initialization for reusable resources.
- Reused TF-IDF vectorizer rather than fitting a new vectorizer for every API request.

### API Implementation

```text
src/matcher/api/
├── __init__.py
└── main.py
```

API tests:

```text
tests/test_api.py
```

### Run the API

Start the development server from the repository root:

```bash
.venv/bin/uvicorn matcher.api.main:app --reload
```

The service runs locally at:

```text
http://127.0.0.1:8000
```

### Available Endpoints

| Endpoint        | Method | Purpose                                |
| --------------- | ------ | -------------------------------------- |
| `/healthz`      | GET    | Check service health and model version |
| `/api/v1/match` | POST   | Match a candidate resume against a job |
| `/docs`         | GET    | Interactive Swagger API documentation  |

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

### Health Check

Request:

```bash
curl http://127.0.0.1:8000/healthz
```

Example response:

```json
{
  "status": "ok",
  "model_version": "hybrid-v1.0"
}
```

### Match Request

Send a JSON request to `/api/v1/match`:

```json
{
  "candidate_resume": "Software engineering graduate with Python, SQL, FastAPI, Git, Docker, and pytest experience.",
  "candidate_years_exp": 1.5,
  "job_title": "Junior AI Engineer",
  "required_skills": ["python", "fastapi", "sql", "docker"],
  "preferred_skills": ["pytest", "redis"]
}
```

Example using curl:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/match" \
  -H "Content-Type: application/json" \
  -d '{
    "candidate_resume": "Software engineering graduate with Python, SQL, FastAPI, Git, Docker, and pytest experience.",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"]
  }'
```

### Match Response

The response includes the matching score, required skills found or missing, model version, processing latency, and a unique request ID.

Illustrative response format:

```json
{
  "score": 76.4,
  "matched_required": ["fastapi", "python", "sql"],
  "missing_required": ["docker"],
  "model_version": "hybrid-v1.0",
  "latency_ms": 11.2,
  "request_id": "req_8f2a1c"
}
```

The score and latency shown above are illustrative. Actual values depend on the input and runtime.

### Request Validation

The API uses Pydantic v2 to validate incoming requests.

| Validation                             | Limit or behavior           |
| -------------------------------------- | --------------------------- |
| Resume text                            | Maximum 50 KiB in UTF-8     |
| Combined required and preferred skills | Maximum 100 entries         |
| Candidate experience                   | Finite, non-negative number |
| Job title                              | Required, non-blank         |
| Skill names                            | Required, non-blank strings |
| Unexpected fields                      | Rejected                    |
| Invalid payload                        | HTTP 422                    |

### Model Initialization and Resource Reuse

The FastAPI lifespan handler initializes the matching resources when the application starts.

- The skill taxonomy is initialized during startup.
- The TF-IDF vocabulary is fitted from taxonomy aliases.
- The hybrid matcher is initialized once.
- The same TF-IDF vectorizer is reused across API requests.
- The matcher is not reconstructed or refitted for each request.

This avoids unnecessary repeated initialization during normal request processing.

### Current API Input Limitation

The current request schema does not include a full job description or a required-years-of-experience field.

Instead:

- The job text is constructed from the job title and required/preferred skills.
- The matcher currently receives `required_years=0.0`.

Therefore, the API's experience component does not represent comparison against a job-specific experience requirement. This limitation should be addressed when the API request schema is extended.

### Run API Tests

Run the API-specific tests:

```bash
.venv/bin/python -m pytest tests/test_api.py -q
```

Run the complete test suite:

```bash
.venv/bin/python -m pytest -q
```

---

## Current Project Structure

```text
resume-matcher-ai/
│
├── configs/
│   └── hybrid_matcher.json
│
├── data/
│   ├── taxonomy.json
│   ├── raw/
│   ├── processed/
│   ├── synthetic/
│   └── evaluation/
│       ├── golden_eval.jsonl
│       ├── golden_eval_metadata.json
│       └── results.json
│
├── scripts/
│   ├── build_golden_eval.py
│   └── evaluate_hybrid_matcher.py
│
├── src/
│   └── matcher/
│       ├── __init__.py
│       ├── dataset.py
│       ├── data_gen.py
│       ├── api/
│       │   ├── __init__.py
│       │   └── main.py
│       ├── taxonomy/
│       │   ├── __init__.py
│       │   └── normalizer.py
│       └── ranking/
│           ├── __init__.py
│           └── hybrid_matcher.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_data_gen.py
│   ├── test_normalizer.py
│   ├── test_hybrid_matcher.py
│   └── test_api.py
│
├── models/
├── outputs/
├── notebooks/
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

The `raw`, `processed`, and `synthetic` directories contain local data files and are excluded from Git where configured. The taxonomy and evaluation benchmark files are version-controlled.

---

## Technology Stack

\<div align="center">

### Core Development

\<img src="[https://skillicons.dev/icons?i=python,git,github,linux,vscode](https://skillicons.dev/icons?i=python,git,github,linux,vscode)" />

### Data Engineering and Machine Learning

\<img src="[https://skillicons.dev/icons?i=pytorch,tensorflow,sklearn](https://skillicons.dev/icons?i=pytorch,tensorflow,sklearn)" />

\<br/>

\<img src="[https://img.shields.io/badge/Pandas-Data%20Manipulation-150458?style=flat-square&logo=pandas&logoColor=white](https://img.shields.io/badge/Pandas-Data%20Manipulation-150458?style=flat-square\&logo=pandas\&logoColor=white)" />
\<img src="[https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square\&logo=numpy\&logoColor=white)" />
\<img src="[https://img.shields.io/badge/PyArrow-Parquet%20Processing-EF7B25?style=flat-square](https://img.shields.io/badge/PyArrow-Parquet%20Processing-EF7B25?style=flat-square)" />
\<img src="[https://img.shields.io/badge/Scikit--learn-TF--IDF%20Similarity-F7931E?style=flat-square&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-TF--IDF%20Similarity-F7931E?style=flat-square\&logo=scikitlearn\&logoColor=white)" />
\<img src="[https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=flat-square&logo=huggingface&logoColor=black](https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=flat-square\&logo=huggingface\&logoColor=black)" />

### Backend and Testing

\<img src="[https://skillicons.dev/icons?i=fastapi,pytest,docker](https://skillicons.dev/icons?i=fastapi,pytest,docker)" />

\</div>

Technologies are introduced as their corresponding project components are implemented.

---

## Getting Started

### Prerequisites

- Python 3.11 or newer.
- Git.
- Internet connection for downloading the primary dataset.

### 1. Clone the Repository

```bash
git clone https://github.com/Chaman4211/resume-matcher-ai.git

cd resume-matcher-ai
```

### 2. Create a Virtual Environment

```bash
python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip
```

### 3. Install Dependencies

Install the project and its development dependencies:

```bash
python -m pip install -e ".[dev]"
```

This installs the project dependencies, including:

- Pandas
- PyArrow
- Scikit-learn
- FastAPI
- Pydantic v2
- Uvicorn
- Pytest
- HTTPX

### 4. Download the Primary Dataset

Install the Hugging Face CLI if it is not already installed:

```bash
python -m pip install huggingface_hub
```

Download the dataset:

```bash
hf download med2425/resume-job-fit-merged-v1 \
  --repo-type dataset \
  --local-dir data/raw/resume-job-fit-merged-v1
```

### 5. Generate Synthetic Recruitment Data

```bash
python -m matcher.data_gen
```

Expected output:

```text
candidates: 300 records
jobs: 60 records
outcomes: 1200 records
Dataset generation completed with seed=42.
```

### 6. Run the Tests

```bash
python -m pytest -q
```

### 7. Run the Hybrid Benchmark

```bash
python scripts/build_golden_eval.py

python scripts/evaluate_hybrid_matcher.py
```

### 8. Start the FastAPI Backend

```bash
uvicorn matcher.api.main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Testing

Testing is an important part of the development process.

Current test coverage includes:

| Test Area            | Validation                                         |
| -------------------- | -------------------------------------------------- |
| Dataset schema       | Required columns                                   |
| Missing values       | Null validation                                    |
| Labels               | Supported classification labels                    |
| Preprocessing        | Text cleaning and feature generation               |
| Parquet loading      | Train/test split loading                           |
| Reproducibility      | Identical generation with seed 42                  |
| Record counts        | 300 candidates, 60 jobs, 1,200 outcomes            |
| Relationships        | Valid candidate/job references                     |
| Timestamps           | Six-month application date coverage                |
| JSONL output         | Byte-identical repeated generation                 |
| Skill taxonomy       | Canonical skill and alias counts                   |
| Alias matching       | Case-insensitive and punctuation-aware matching    |
| Overlapping aliases  | Longest matching alias takes priority              |
| False positives      | Google, standalone Go, R inside React              |
| Duplicate handling   | Unique canonical skills and matched aliases        |
| Input validation     | Empty text and non-string input                    |
| Hybrid matching      | Weighted score calculation                         |
| Guardrails           | Mandatory skill coverage cap                       |
| Component scores     | Values bounded between 0 and 100                   |
| Configuration        | Weight and guardrail validation                    |
| Experience alignment | Valid and invalid experience inputs                |
| Explainability       | Matched and missing skill reporting                |
| API health           | Health status and model version                    |
| API matching         | Valid resume-to-job matching response              |
| API validation       | Invalid types, blank values, and unexpected fields |
| Resume size          | Rejection of text exceeding 50 KiB                 |
| Skill limit          | Rejection of more than 100 combined skills         |
| Missing skills       | Reporting of unmatched mandatory skills            |

**Latest full test result:**

```text
97 passed
```

Run the complete test suite:

```bash
.venv/bin/python -m pytest -q
```

Run API-specific tests:

```bash
.venv/bin/python -m pytest tests/test_api.py -q
```

---

## Development Roadmap

| Module | Development Focus                            | Status      |
| ------ | -------------------------------------------- | ----------- |
| Week 1 | Project setup and skill data plan            | Completed   |
| Week 2 | SQL features and resume parsing              | Completed   |
| Week 3 | Matching engine and FastAPI backend          | Completed   |
| Week 4 | Fairness checks and safe AI advice           | Planned     |
| Week 5 | Quality tests, red-teaming and documentation | Planned     |
| Week 6 | Final release and walkthrough                | Planned     |

### Implemented Features

- [x] Python project structure and packaging
- [x] Hugging Face dataset integration
- [x] Parquet dataset loading
- [x] Dataset validation and preprocessing
- [x] Deterministic synthetic data generator
- [x] Reproducibility tests
- [x] Resume skill extraction
- [x] Skill taxonomy and normalization
- [x] Punctuation-aware alias matching
- [x] Normalizer edge-case tests
- [x] SQL-based feature engineering
- [x] Hybrid matching algorithm
- [x] Configurable matching weights
- [x] Mandatory skill coverage guardrail
- [x] Explainable matching scores
- [x] Synthetic ranking benchmark
- [x] Precision\@5 and NDCG\@10 evaluation
- [x] FastAPI matching endpoint
- [x] FastAPI health endpoint
- [x] Pydantic v2 request validation
- [x] Reusable TF-IDF vectorizer initialization
- [x] API automated tests

### Planned Features

- [ ] ML-based fit classification
- [ ] Fairness and bias evaluation
- [ ] Extend API with full job descriptions and required experience
- [ ] Final evaluation and deployment

---

## Responsible AI

Recruitment predictions can influence important opportunities.

This project aims to develop matching assistance rather than an automated hiring authority.

Important considerations include:

- Bias and fairness across candidate groups.
- Explainability of matching results.
- Limitations of training labels.
- Data privacy and secure processing.
- Human oversight in recruitment decisions.
- Avoiding automated rejection based solely on matching scores.

A matching score should support human review, not replace human judgment.

---

## Author

\<div align="center">

### Chaman Afzaal

**Software Engineering Graduate | Data Engineer | AI/ML**

\<a href="[https://github.com/Chaman4211](https://github.com/Chaman4211)">   \<img src="[https://img.shields.io/badge/GitHub-Chaman4211-181717?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/GitHub-Chaman4211-181717?style=for-the-badge\&logo=github\&logoColor=white)" /> \</a>

\<a href="[https://github.com/Chaman4211/resume-matcher-ai](https://github.com/Chaman4211/resume-matcher-ai)">   \<img src="[https://img.shields.io/badge/Repository-Resume%20Matcher%20AI-2563EB?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/Repository-Resume%20Matcher%20AI-2563EB?style=for-the-badge\&logo=github\&logoColor=white)" /> \</a>

\</div>

---

\<div align="center">

### Building reliable data pipelines and practical machine learning systems.

\<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,50:7C3AED,100:06B6D4&height=120&section=footer](https://capsule-render.vercel.app/api?type=waving\&color=0:2563EB,50:7C3AED,100:06B6D4\&height=120\&section=footer)" width="100%" />

\</div>
