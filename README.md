
<div align="center">

# Resume Matcher AI

### Intelligent Resume–Job Matching | Machine Learning | Data Engineering

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=21&duration=3000&pause=900&color=36BCF7&center=true&vCenter=true&width=750&lines=Turning+Resumes+Into+Structured+Data;Intelligent+Resume+%2B+Job+Matching;Skill+Extraction+%7C+Feature+Engineering;Building+Explainable+ML+Systems" alt="Animated typing banner" />
</a>

<br/>

<a href="https://github.com/Chaman4211/resume-matcher-ai">
  <img src="https://img.shields.io/badge/Project-Resume%20Matcher%20AI-2563EB?style=for-the-badge&logo=github&logoColor=white" />
</a>
<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Status-In%20Development-F59E0B?style=for-the-badge&logo=gitbook&logoColor=white" />

<br/><br/>

[Overview](#-overview) · [Dataset](#-dataset) · [Architecture](#-architecture) · [Installation](#-getting-started) · [Testing](#-testing) · [Roadmap](#-development-roadmap)

</div>

---

## About the Project

**Resume Matcher AI** is a machine learning project focused on understanding the relationship between candidate resumes and job descriptions.

The goal is to develop an intelligent matching pipeline that processes unstructured resume information, extracts relevant skills, engineers meaningful features, and predicts how well a candidate aligns with a job opportunity.

The project combines practical data engineering with machine learning development, with an emphasis on reproducibility, explainability, data quality, and responsible AI.

### Key Objectives

- Build reliable resume and job-description data pipelines.
- Extract and normalize technical and professional skills.
- Engineer candidate–job matching features.
- Develop machine learning models for fit classification.
- Evaluate model performance using class-aware metrics.
- Investigate fairness and potential bias in recruitment predictions.
- Expose matching functionality through a FastAPI backend.

## Dataset

### 1. Primary Dataset — Hugging Face

**Dataset:** [med2425/resume-job-fit-merged-v1](https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1)

The primary data source contains resume–job-description pairs with three matching categories.

<div align="center">

| Dataset Split | Records |
|:---:|---:|
| Training | **80,017** |
| Testing | **13,716** |
| **Total** | **93,733** |

</div>

#### Classification Labels

| Label | Meaning |
|---|---|
| Good Fit | Strong alignment between resume and job requirements |
| Potential Fit | Partial alignment with the job requirements |
| No Fit | Limited alignment with the job requirements |

#### Dataset Characteristics

- Resume and job-description text.
- Resume and job domains.
- Three-class matching labels.
- Parquet-based storage.
- Separate training and testing splits.

#### Data Quality and Limitations

Transparency about the dataset is important:

- The training data includes generated smart pairs derived from publicly sourced datasets.
- The test examples are synthetically generated.
- Labels were produced using an AI model, not verified recruitment outcomes.
- The training and test splits share some exact resume texts.
- The dataset does not specify a license in its Hugging Face metadata.

For these reasons, model evaluation will consider possible data leakage, class imbalance, and limitations of AI-generated labels. The dataset should not be treated as evidence of actual hiring decisions. Original dataset licenses must be checked before redistribution or commercial use.

### 2. Secondary Dataset — Deterministic Synthetic Generator

A separate generator implements the internship's structured recruitment-data requirements.

<div align="center">

| Entity | Generated Records |
|:---:|---:|
| Candidate Profiles | **300** |
| Job Postings | **60** |
| Application Outcomes | **1,200** |

</div>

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

Generate all three files:

```bash
.venv/bin/python -m matcher.data_gen
```

## Architecture

The project is being developed in stages.

```text
                 RESUME MATCHER AI
                         |
              +----------+----------+
              |                     |
        Resume Dataset         Job Dataset
              |                     |
              +----------+----------+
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
                Matching Engine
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

The taxonomy is maintained in `data/taxonomy.json`.

The extraction and normalization logic is implemented in:

```text
src/matcher/taxonomy/normalizer.py
```

### Current Project Structure

```text
resume-matcher-ai/
│
├── src/
│   └── matcher/
│       ├── __init__.py
│       ├── dataset.py
│       ├── data_gen.py
│       └── taxonomy/
│           ├── __init__.py
│           └── normalizer.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_data_gen.py
│   └── test_normalizer.py
│
├── data/
│   ├── taxonomy.json
│   ├── raw/
│   ├── processed/
│   └── synthetic/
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

The `raw`, `processed`, and `synthetic` directories contain local data files and are excluded from Git where configured. The taxonomy JSON file is version-controlled.

## Technology Stack

<div align="center">

### Core Development

<img src="https://skillicons.dev/icons?i=python,git,github,linux,vscode" />

### Data Engineering and Machine Learning

<img src="https://skillicons.dev/icons?i=pytorch,tensorflow,sklearn" />

<br/>

<img src="https://img.shields.io/badge/Pandas-Data%20Manipulation-150458?style=flat-square&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/PyArrow-Parquet%20Processing-EF7B25?style=flat-square" />
<img src="https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />

### Backend and Testing

<img src="https://skillicons.dev/icons?i=fastapi,pytest,docker" />

</div>

Technologies are introduced as their corresponding project components are implemented.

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

```bash
python -m pip install -r requirements.txt

python -m pip install -e .
```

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

### 5. Generate Synthetic Data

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

### 6. Run Tests

```bash
python -m pytest -q
```

## Testing

Testing is an important part of the development process.

Current test coverage includes:

| Test Area | Validation |
|---|---|
| Dataset schema | Required columns |
| Missing values | Null validation |
| Labels | Supported classification labels |
| Preprocessing | Text cleaning and feature generation |
| Parquet loading | Train/test split loading |
| Reproducibility | Identical generation with seed 42 |
| Record counts | 300 candidates, 60 jobs, 1,200 outcomes |
| Relationships | Valid candidate/job references |
| Timestamps | Six-month application date coverage |
| JSONL output | Byte-identical repeated generation |
| Skill taxonomy | Canonical skill and alias counts |
| Alias matching | Case-insensitive and punctuation-aware matching |
| Overlapping aliases | Longest matching alias takes priority |
| False positives | Google, standalone Go, R inside React |
| Duplicate handling | Unique canonical skills and matched aliases |
| Input validation | Empty text and non-string input |

**Current test result:**

```text
45 passed
```

Run the full suite:

```bash
.venv/bin/python -m pytest -v
```

## Evaluation Strategy

Because the primary dataset has an imbalanced label distribution, evaluation will include:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Per-class performance
- Confusion matrix
- Leakage-aware validation

The objective is to evaluate how well the system distinguishes different fit categories, rather than optimizing accuracy alone.

## Development Roadmap

| Module | Development Focus | Status |
|---|---|---|
| Week 1 | Project setup and skill data plan | Completed |
| Week 2 | SQL features and resume parsing | Completed |
| Week 3 | Matching engine and FastAPI backend | Planned |
| Week 4 | Fairness checks and safe AI advice | Planned |
| Week 5 | Quality tests, red-teaming and documentation | Planned |
| Week 6 | Final release and walkthrough | Planned |

### Planned Features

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
- [ ] Hybrid matching algorithm
- [ ] ML-based fit classification
- [ ] Explainable matching scores
- [ ] Fairness and bias evaluation
- [ ] FastAPI backend
- [ ] Final evaluation and deployment

## Responsible AI

Recruitment predictions can influence important opportunities.

This project aims to develop matching assistance rather than an automated hiring authority.

Future development will consider:

- Bias and fairness across candidate groups.
- Explainability of matching results.
- Limitations of training labels.
- Data privacy and secure processing.
- Human oversight in recruitment decisions.

## Author

<div align="center">

### Chaman Afzaal

**Software Engineering Graduate | Data Engineer | AI/ML**

<a href="https://github.com/Chaman4211">
  <img src="https://img.shields.io/badge/GitHub-Chaman4211-181717?style=for-the-badge&logo=github&logoColor=white" />
</a>

<a href="https://github.com/Chaman4211/resume-matcher-ai">
  <img src="https://img.shields.io/badge/Repository-Resume%20Matcher%20AI-2563EB?style=for-the-badge&logo=github&logoColor=white" />
</a>

</div>

---

<div align="center">

### Building reliable data pipelines and practical machine learning systems.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,50:7C3AED,100:06B6D4&height=120&section=footer" width="100%" />

</div>
