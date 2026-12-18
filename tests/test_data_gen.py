import json
from datetime import datetime
from pathlib import Path

from matcher.data_gen import generate_dataset, save_dataset


def test_generate_dataset_is_deterministic():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)

    assert run1 == run2


def test_generate_dataset_has_required_record_counts():
    dataset = generate_dataset(seed=42)

    assert len(dataset["candidates"]) == 300
    assert len(dataset["jobs"]) == 60
    assert len(dataset["outcomes"]) == 1200


def test_candidate_schema_and_experience():
    dataset = generate_dataset(seed=42)

    for candidate in dataset["candidates"]:
        assert {
            "candidate_id", "city", "years_exp",
            "raw_skills", "resume_text",
        } == set(candidate)
        assert 0 <= candidate["years_exp"] <= 10

    assert any(c["years_exp"] == 0 for c in dataset["candidates"])
    assert any(not c["raw_skills"] for c in dataset["candidates"])


def test_job_schema():
    dataset = generate_dataset(seed=42)

    for job in dataset["jobs"]:
        assert {
            "job_id", "title", "required_skills",
            "preferred_skills", "created_at",
        } == set(job)
        assert len(job["required_skills"]) >= 2
        assert len(job["preferred_skills"]) >= 1


def test_outcome_schema_and_references():
    dataset = generate_dataset(seed=42)

    candidate_ids = {c["candidate_id"] for c in dataset["candidates"]}
    job_ids = {j["job_id"] for j in dataset["jobs"]}

    pairs = set()

    for outcome in dataset["outcomes"]:
        assert set(outcome) == {
            "candidate_id", "job_id", "applied_at", "shortlisted"
        }
        assert outcome["candidate_id"] in candidate_ids
        assert outcome["job_id"] in job_ids
        assert outcome["shortlisted"] in (0, 1)
        pairs.add((outcome["candidate_id"], outcome["job_id"]))

    assert len(pairs) == 1200


def test_timestamps_cover_six_months():
    dataset = generate_dataset(seed=42)

    timestamps = [
        datetime.fromisoformat(record["applied_at"])
        for record in dataset["outcomes"]
    ]

    assert {timestamp.month for timestamp in timestamps} == {
        1, 2, 3, 4, 5, 6
    }
    assert min(timestamps).year == 2025
    assert max(timestamps).year == 2025


def test_generated_data_contains_messy_skill_variants():
    dataset = generate_dataset(seed=42)

    all_skills = {
        skill
        for candidate in dataset["candidates"]
        for skill in candidate["raw_skills"]
    }

    assert "Python" in all_skills
    assert "python " in all_skills
    assert "Node.js" in all_skills
    assert "NodeJS" in all_skills


def test_save_dataset_produces_reproducible_jsonl(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    save_dataset(first_dir, seed=42)
    save_dataset(second_dir, seed=42)

    for name in ("candidates", "jobs", "outcomes"):
        first_file = first_dir / f"{name}.jsonl"
        second_file = second_dir / f"{name}.jsonl"

        assert first_file.read_bytes() == second_file.read_bytes()

        records = [
            json.loads(line)
            for line in first_file.read_text(encoding="utf-8").splitlines()
        ]
        assert records


def test_save_dataset_creates_expected_files(tmp_path):
    save_dataset(tmp_path, seed=42)

    assert sorted(path.name for path in Path(tmp_path).iterdir()) == [
        "candidates.jsonl",
        "jobs.jsonl",
        "outcomes.jsonl",
    ]
