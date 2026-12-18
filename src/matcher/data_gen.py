import json
import random
from datetime import datetime, timedelta
from pathlib import Path

SKILLS = [
    "Python", "python ", "SQL", "PostgreSQL", "Java",
    "JavaScript", "Node.js", "NodeJS", "React", "React.js",
    "FastAPI", "Django", "Flask", "Machine Learning",
    "scikit-learn", "Pandas", "NumPy", "PyTorch",
    "TensorFlow", "Docker", "Git", "AWS", "Azure",
    "Excel", "Power BI", "Tableau", "Linux", "Spark",
    "Hadoop", "C++", "HTML", "CSS",
]

CITIES = [
    "Lahore", "Karachi", "Islamabad", "Rawalpindi",
    "Faisalabad", "Multan", "Peshawar", "Remote",
]

JOB_TITLES = [
    "Python Developer",
    "Data Engineer",
    "Data Analyst",
    "Machine Learning Engineer",
    "Backend Developer",
    "Frontend Developer",
    "Full Stack Developer",
    "Software Engineer",
    "Business Intelligence Analyst",
    "AI Engineer",
]

START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2025, 6, 30, 23, 59, 59)


def _random_timestamp(rng: random.Random) -> str:
    seconds = int((END_DATE - START_DATE).total_seconds())
    offset = rng.randint(0, seconds)
    return (START_DATE + timedelta(seconds=offset)).isoformat()


def generate_dataset(seed: int = 42) -> dict:
    rng = random.Random(seed)

    candidates = []

    for index in range(300):
        years_exp = rng.choices(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 10],
            weights=[25, 15, 12, 10, 9, 8, 7, 6, 5, 3],
            k=1,
        )[0]

        skill_count = rng.choices(
            [0, 1, 2, 3, 4, 5, 6, 8, 10],
            weights=[5, 8, 12, 15, 18, 16, 12, 9, 5],
            k=1,
        )[0]

        raw_skills = rng.sample(SKILLS, k=skill_count)
        city = rng.choice(CITIES)

        resume_text = (
            f"Candidate with {years_exp} years of experience. "
            f"Skills: {', '.join(raw_skills)}. "
            f"Location: {city}."
        )

        if years_exp == 0:
            resume_text = (
                f"Recent graduate seeking an entry-level opportunity. "
                f"Skills: {', '.join(raw_skills)}. Location: {city}."
            )

        candidates.append({
            "candidate_id": f"CAND-{index + 1:04d}",
            "city": city,
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })

    jobs = []

    for index in range(60):
        required_count = rng.randint(2, 5)
        required_skills = rng.sample(SKILLS, k=required_count)

        remaining_skills = [
            skill for skill in SKILLS if skill not in required_skills
        ]
        preferred_skills = rng.sample(
            remaining_skills,
            k=rng.randint(1, 3),
        )

        jobs.append({
            "job_id": f"JOB-{index + 1:03d}",
            "title": rng.choice(JOB_TITLES),
            "required_skills": required_skills,
            "preferred_skills": preferred_skills,
            "created_at": _random_timestamp(rng),
        })

    possible_pairs = [
        (candidate["candidate_id"], job["job_id"])
        for candidate in candidates
        for job in jobs
    ]
    selected_pairs = rng.sample(possible_pairs, k=1200)

    candidate_lookup = {
        candidate["candidate_id"]: candidate
        for candidate in candidates
    }
    job_lookup = {
        job["job_id"]: job
        for job in jobs
    }

    outcomes = []

    for candidate_id, job_id in selected_pairs:
        candidate = candidate_lookup[candidate_id]
        job = job_lookup[job_id]

        candidate_skills = {
            skill.strip().lower().replace(".", "")
            for skill in candidate["raw_skills"]
        }
        required_skills = {
            skill.strip().lower().replace(".", "")
            for skill in job["required_skills"]
        }

        overlap = len(candidate_skills & required_skills)
        experience = candidate["years_exp"]

        probability = 0.08 + (overlap * 0.15) + min(experience * 0.035, 0.25)
        probability = min(probability, 0.90)

        shortlisted = int(rng.random() < probability)

        outcomes.append({
            "candidate_id": candidate_id,
            "job_id": job_id,
            "applied_at": _random_timestamp(rng),
            "shortlisted": shortlisted,
        })

    return {
        "candidates": candidates,
        "jobs": jobs,
        "outcomes": outcomes,
    }


def save_dataset(output_dir: str | Path, seed: int = 42) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset = generate_dataset(seed)

    for name, records in dataset.items():
        file_path = output_path / f"{name}.jsonl"
        with file_path.open("w", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    return dataset


if __name__ == "__main__":
    generated = save_dataset("data/synthetic", seed=42)

    for name, records in generated.items():
        print(f"{name}: {len(records)} records")

    print("Dataset generation completed with seed=42.")
