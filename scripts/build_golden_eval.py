"""Build a deterministic, rationale-backed synthetic ranking benchmark."""

import json
from pathlib import Path

OUTPUT = Path("data/evaluation/golden_eval.jsonl")

JOBS = [
    {
        "family": "AI/ML",
        "title": "Junior Machine Learning Engineer",
        "required_years": 0,
        "required": ["python", "pandas", "numpy", "scikit-learn"],
        "preferred": ["pytorch", "matplotlib"],
    },
    {
        "family": "AI/ML",
        "title": "NLP Engineer",
        "required_years": 1,
        "required": ["python", "pytorch", "transformers", "numpy"],
        "preferred": ["huggingface", "scikit-learn"],
    },
    {
        "family": "AI/ML",
        "title": "Applied AI Engineer",
        "required_years": 1,
        "required": ["python", "tensorflow", "pandas", "scikit-learn"],
        "preferred": ["keras", "docker"],
    },
    {
        "family": "Backend",
        "title": "Python Backend Developer",
        "required": ["python", "fastapi", "postgresql", "docker", "rest-api"],
        "preferred": ["redis", "git"],
        "required_years": 1,
    },
    {
        "family": "Backend",
        "title": "Java Backend Developer",
        "required_years": 2,
        "required": ["java", "spring-boot", "postgresql", "docker", "rest-api"],
        "preferred": ["kubernetes", "redis"],
    },
    {
        "family": "Backend",
        "title": "Node.js Backend Developer",
        "required_years": 1,
        "required": ["nodejs", "express", "mongodb", "docker", "rest-api"],
        "preferred": ["redis", "graphql"],
    },
    {
        "family": "Frontend",
        "title": "React Frontend Developer",
        "required_years": 0,
        "required": ["react", "javascript", "typescript", "html", "css"],
        "preferred": ["tailwind-css", "vite"],
    },
    {
        "family": "Frontend",
        "title": "Vue Frontend Developer",
        "required_years": 1,
        "required": ["vue", "javascript", "typescript", "html", "css"],
        "preferred": ["sass", "vite"],
    },
    {
        "family": "Frontend",
        "title": "Angular Frontend Developer",
        "required_years": 1,
        "required": ["angular", "javascript", "typescript", "html", "css"],
        "preferred": ["sass", "bootstrap"],
    },
    {
        "family": "Data Engineering",
        "title": "Junior Data Engineer",
        "required_years": 0,
        "required": ["python", "sql", "apache-spark", "airflow", "postgresql"],
        "preferred": ["dbt", "docker"],
    },
    {
        "family": "Data Engineering",
        "title": "Analytics Engineer",
        "required_years": 2,
        "required": ["sql", "dbt", "snowflake", "python", "airflow"],
        "preferred": ["bigquery", "git"],
    },
    {
        "family": "Data Engineering",
        "title": "Big Data Engineer",
        "required_years": 2,
        "required": ["apache-spark", "hadoop", "apache-kafka", "python", "sql"],
        "preferred": ["databricks", "docker"],
    },
]

WRONG_STACKS = {
    "AI/ML": ["react", "javascript", "html", "css"],
    "Backend": ["pandas", "numpy", "matplotlib", "scikit-learn"],
    "Frontend": ["apache-spark", "hadoop", "airflow", "postgresql"],
    "Data Engineering": ["react", "vue", "angular", "css"],
}

RATIONALES = {
    3: "Ideal synthetic example: covers every mandatory skill and includes the preferred skill assigned by the benchmark rules.",
    2: "Strong synthetic example: covers most mandatory skills but has one deliberate mandatory-skill gap.",
    1: "Adjacent synthetic example: has limited transferable overlap but lacks most role-specific mandatory skills.",
    0: "Mismatch synthetic example: similar or adjacent job-title wording, but lacks the mandatory technical stack.",
}

def make_resume(title, skills, index, long_form):
    skill_text = ", ".join(skills) if skills else "No listed matching technical skills"
    base = (
        f"{title} candidate. Technical skills: {skill_text}. "
        "Completed practical coursework and portfolio projects. "
    )
    if long_form:
        base += (
            "Worked on documented software projects, version-controlled code, "
            "debugged implementation issues, wrote project documentation, "
            "and collaborated through structured development tasks. "
            "Interested in improving engineering quality and maintainability."
        )
    return base

def main():
    records = []
    pair_number = 0

    for job_index, job in enumerate(JOBS, start=1):
        job_id = f"JOB-{job_index:02d}"
        description = (
            f"{job['title']}. Required technical skills: "
            f"{', '.join(job['required'])}. "
            f"Preferred skills: {', '.join(job['preferred'])}. "
            "The role involves building, testing, maintaining, and documenting "
            "production-oriented software projects."
        )

        for candidate_index, relevance in enumerate(
            [3, 3, 2, 2, 2, 1, 1, 1, 0, 0],
            start=1,
        ):
            pair_number += 1

            if relevance == 3:
                skills = list(job["required"]) + list(job["preferred"][:1])
            elif relevance == 2:
                skills = list(job["required"][:-1]) + list(job["preferred"][:1])
            elif relevance == 1:
                skills = list(job["required"][:1]) + list(job["preferred"][:1])
            else:
                skills = list(WRONG_STACKS[job["family"]])

            years = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4][candidate_index - 1]
            long_form = candidate_index % 2 == 0

            if years == 0:
                experience_level = "fresh_graduate"
            elif years <= 2:
                experience_level = "early_career"
            else:
                experience_level = "experienced"

            candidate_id = f"CAND-{pair_number:04d}"
            resume = make_resume(job["title"], skills, pair_number, long_form)

            records.append({
                "pair_id": f"PAIR-{pair_number:04d}",
                "job_id": job_id,
                "candidate_id": candidate_id,
                "role_family": job["family"],
                "experience_level": experience_level,
                "candidate_years_experience": years,
                "required_years_experience": job["required_years"],
                "resume_length": "long" if long_form else "short",
                "resume_text": resume,
                "job_title": job["title"],
                "job_description": description,
                "required_skills": job["required"],
                "preferred_skills": job["preferred"],
                "relevance": relevance,
                "is_hard_negative": relevance == 0,
                "label_rationale": RATIONALES[relevance],
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )

    metadata = {
        "dataset_name": "Resume Matcher Golden Ranking Benchmark",
        "version": "1.0.0",
        "dataset_type": "synthetic",
        "label_provenance": (
            "Deterministic labels assigned from explicitly defined synthetic "
            "candidate archetypes and role-specific skill requirements. "
            "Not human-reviewed hiring decisions."
        ),
        "record_count": len(records),
        "job_count": len(JOBS),
        "role_families": ["AI/ML", "Backend", "Frontend", "Data Engineering"],
        "pairs_per_job": 10,
        "hard_negative_count": sum(row["is_hard_negative"] for row in records),
        "relevance_distribution": {
            str(label): sum(row["relevance"] == label for row in records)
            for label in range(4)
        },
        "precision_at_5": {
            "relevant_label_threshold": 2,
            "aggregation": "macro_average_across_jobs",
        },
        "ndcg_at_10": {
            "relevance_labels": [0, 1, 2, 3],
            "gain": "2^relevance - 1",
            "aggregation": "macro_average_across_jobs",
        },
        "limitations": [
            "Synthetic resumes and job descriptions.",
            "Labels are rule-assigned, not independently human-reviewed.",
            "Relevance labels are primarily constructed from mandatory-skill coverage, which is also the keyword baseline signal; this creates circularity and favors the baseline by construction.",
            "Hybrid ranking differences reflect the prescribed combination of features on synthetic examples, not independently validated hiring quality.",
            "Resume project statements are generic and do not establish independently verified project experience.",
        ],
    }

    Path("data/evaluation/golden_eval_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()
