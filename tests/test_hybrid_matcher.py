import json

import pytest

from matcher.ranking.hybrid_matcher import HybridMatcher


@pytest.fixture
def config_path(tmp_path):
    config = {
        "weights": {
            "mandatory_skill_coverage": 0.55,
            "preferred_skill_coverage": 0.20,
            "text_similarity_cosine": 0.15,
            "experience_alignment": 0.10,
        },
        "guardrails": {
            "minimum_mandatory_coverage": 0.50,
            "maximum_score_below_minimum": 55.0,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


@pytest.fixture
def matcher(config_path):
    return HybridMatcher(config_path)


def test_matcher_loads_configured_weights(matcher):
    assert sum(matcher.weights.values()) == pytest.approx(1.0)


def test_mandatory_skill_guardrail_caps_score(matcher):
    result = matcher.score(
        resume_text="Python developer with SQL experience.",
        job_description="Python SQL PyTorch Docker PostgreSQL required.",
        required_skills=["python", "sql", "pytorch", "docker", "postgresql"],
        preferred_skills=["pandas"],
        candidate_years=5,
        required_years=2,
    )

    assert result.mandatory_skill_coverage < 0.50
    assert result.final_score <= 55.0
    assert result.missing_required_skills == (
        "docker",
        "postgresql",
        "pytorch",
    )


def test_all_components_are_between_zero_and_one(matcher):
    result = matcher.score(
        resume_text="Python SQL pandas scikit-learn Docker",
        job_description="Python SQL pandas scikit-learn Docker developer",
        required_skills=["python", "sql", "pandas"],
        preferred_skills=["scikit-learn", "docker"],
        candidate_years=3,
        required_years=2,
    )

    components = [
        result.mandatory_skill_coverage,
        result.preferred_skill_coverage,
        result.text_similarity_cosine,
        result.experience_alignment,
    ]

    assert all(0.0 <= value <= 1.0 for value in components)
    assert 0.0 <= result.final_score <= 100.0


def test_matched_and_missing_skills_are_explained(matcher):
    result = matcher.score(
        resume_text="Python and pandas developer",
        job_description="Python pandas SQL developer",
        required_skills=["python", "pandas", "sql"],
        preferred_skills=["numpy"],
        candidate_years=1,
        required_years=1,
    )

    assert result.matched_required_skills == ("pandas", "python")
    assert result.missing_required_skills == ("sql",)
    assert result.matched_preferred_skills == ()


def test_empty_text_returns_zero_similarity(matcher):
    result = matcher.score(
        resume_text="the and is",
        job_description="the and is",
        required_skills=["python"],
        preferred_skills=[],
        candidate_years=0,
        required_years=0,
    )

    assert result.text_similarity_cosine == 0.0


def test_negative_experience_is_rejected(matcher):
    with pytest.raises(ValueError, match="cannot be negative"):
        matcher.score(
            resume_text="Python developer",
            job_description="Python developer",
            required_skills=["python"],
            preferred_skills=[],
            candidate_years=-1,
            required_years=1,
        )


def test_invalid_weight_total_is_rejected(config_path):
    config = json.loads(config_path.read_text())
    config["weights"]["experience_alignment"] = 0.50
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="sum to 1.0"):
        HybridMatcher(config_path)

@pytest.mark.parametrize("field", ["required_skills", "preferred_skills"])
def test_skill_inputs_must_be_lists(matcher, field):
    inputs = {
        "resume_text": "Python developer",
        "job_description": "Python developer",
        "required_skills": ["python"],
        "preferred_skills": [],
        "candidate_years": 1,
        "required_years": 1,
    }
    inputs[field] = "python"

    with pytest.raises(TypeError, match="must be a list"):
        matcher.score(**inputs)


@pytest.mark.parametrize("field", ["required_skills", "preferred_skills"])
@pytest.mark.parametrize("skills", [[""], ["python", 123]])
def test_skill_inputs_reject_invalid_entries(matcher, field, skills):
    inputs = {
        "resume_text": "Python developer",
        "job_description": "Python developer",
        "required_skills": ["python"],
        "preferred_skills": [],
        "candidate_years": 1,
        "required_years": 1,
    }
    inputs[field] = skills

    with pytest.raises(ValueError, match="non-empty strings"):
        matcher.score(**inputs)


@pytest.mark.parametrize("field", ["candidate_years", "required_years"])
@pytest.mark.parametrize("value", [True, "2"])
def test_experience_rejects_invalid_types(matcher, field, value):
    inputs = {
        "resume_text": "Python developer",
        "job_description": "Python developer",
        "required_skills": ["python"],
        "preferred_skills": [],
        "candidate_years": 1,
        "required_years": 1,
    }
    inputs[field] = value

    with pytest.raises(TypeError, match="finite numbers"):
        matcher.score(**inputs)


@pytest.mark.parametrize("field", ["candidate_years", "required_years"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_experience_rejects_non_finite_values(matcher, field, value):
    inputs = {
        "resume_text": "Python developer",
        "job_description": "Python developer",
        "required_skills": ["python"],
        "preferred_skills": [],
        "candidate_years": 1,
        "required_years": 1,
    }
    inputs[field] = value

    with pytest.raises(ValueError, match="finite"):
        matcher.score(**inputs)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_invalid_config_weights_are_rejected(config_path, value):
    config = json.loads(config_path.read_text())
    config["weights"]["experience_alignment"] = value
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="Weights"):
        HybridMatcher(config_path)


@pytest.mark.parametrize("field", [
    "minimum_mandatory_coverage",
    "maximum_score_below_minimum",
])
@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_invalid_guardrail_values_are_rejected(config_path, field, value):
    config = json.loads(config_path.read_text())
    config["guardrails"][field] = value
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError):
        HybridMatcher(config_path)
