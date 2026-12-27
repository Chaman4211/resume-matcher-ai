"""Tests for punctuation-aware skill normalization."""

import json
from pathlib import Path

import pytest

from matcher.taxonomy.normalizer import extract_skills


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python developer", ["python"]),
        ("Node.js and NodeJS", ["nodejs"]),
        ("Vue3 and Vue.js", ["vue"]),
        ("Vue 3 developer", ["vue"]),
        ("sklearn and scikit-learn", ["scikit-learn"]),
        ("C++ developer", ["cpp"]),
        ("C# developer", ["csharp"]),
        (".NET developer", ["dotnet"]),
        ("Postgres and PostgreSQL", ["postgresql"]),
        ("PyTorch and TensorFlow", ["pytorch", "tensorflow"]),
        ("Docker and Kubernetes", ["docker", "kubernetes"]),
    ],
)
def test_extracts_canonical_skills(text, expected):
    result = extract_skills(text)
    assert result["canonical_skills"] == expected


def test_deduplicates_repeated_skills():
    result = extract_skills("Python, python, PYTHON")
    assert result["canonical_skills"] == ["python"]
    assert len(result["matched_aliases"]) == 1


def test_preserves_original_alias_casing():
    result = extract_skills("PYTHON and NodeJS")
    assert result["matched_aliases"] == ["NodeJS", "PYTHON"]


def test_does_not_match_go_inside_google():
    result = extract_skills("Google Analytics")
    assert "golang" not in result["canonical_skills"]


def test_does_not_match_go_inside_good():
    result = extract_skills("Good teamwork and communication")
    assert "golang" not in result["canonical_skills"]


def test_does_not_match_standalone_go():
    result = extract_skills("I want to go to work")
    assert "golang" not in result["canonical_skills"]


def test_matches_explicit_go_programming_phrase():
    result = extract_skills("Experience with Go programming")
    assert "golang" in result["canonical_skills"]


def test_does_not_match_r_inside_react():
    result = extract_skills("React developer")
    assert result["canonical_skills"] == ["react"]


def test_does_not_match_short_ai_token():
    result = extract_skills("said the candidate")
    assert "ai" not in result["canonical_skills"]


def test_does_not_match_c_inside_cpp():
    result = extract_skills("C++ developer")
    assert result["canonical_skills"] == ["cpp"]


def test_empty_string_returns_empty_lists():
    assert extract_skills("") == {
        "canonical_skills": [],
        "matched_aliases": [],
    }


def test_whitespace_returns_empty_lists():
    assert extract_skills("   \n\t  ") == {
        "canonical_skills": [],
        "matched_aliases": [],
    }


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        extract_skills(None)


def test_canonical_skills_are_sorted_and_unique():
    result = extract_skills("Python, Docker, React, Python")
    assert result["canonical_skills"] == ["docker", "python", "react"]


def test_punctuation_does_not_break_alias_matching():
    result = extract_skills("(C++) [C#], .NET; Node.js!")
    assert result["canonical_skills"] == [
        "cpp",
        "csharp",
        "dotnet",
        "nodejs",
    ]


def test_taxonomy_has_required_skill_and_alias_counts():
    path = Path(__file__).resolve().parents[1] / "data" / "taxonomy.json"
    taxonomy = json.loads(path.read_text(encoding="utf-8"))

    assert len(taxonomy) >= 60
    assert sum(len(aliases) for aliases in taxonomy.values()) >= 80


def test_duplicate_aliases_do_not_duplicate_matched_output():
    result = extract_skills("Python python PYTHON")
    assert result["matched_aliases"] == ["PYTHON"]


def test_longest_overlapping_alias_takes_priority():
    result = extract_skills("Vue 3 developer")
    assert result["matched_aliases"] == ["Vue 3"]


def test_shorter_alias_is_kept_when_not_overlapping():
    result = extract_skills("Vue and Vue 3")
    assert result["matched_aliases"] == ["Vue", "Vue 3"]

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("redis.", ["redis"]),
        ("git.", ["git"]),
        ("redis, git.", ["git", "redis"]),
        ("(docker)", ["docker"]),
        ("rediscover", []),
        ("gitlab", []),
    ],
)
def test_skill_matching_handles_sentence_punctuation_without_partial_tokens(
    text, expected
):
    result = extract_skills(text)
    assert result["canonical_skills"] == expected
