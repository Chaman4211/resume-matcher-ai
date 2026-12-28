"""Tests for the FastAPI resume matching service."""

import pytest
from fastapi.testclient import TestClient

from matcher.api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    return {
        "candidate_resume": (
            "Software engineering graduate with Python, SQL, FastAPI, "
            "Git, Docker, and pytest experience."
        ),
        "candidate_years_exp": 1.5,
        "job_title": "Junior AI Engineer",
        "required_skills": ["python", "fastapi", "sql", "docker"],
        "preferred_skills": ["pytest", "redis"],
    }


def test_health_endpoint_reports_loaded_model(client):
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "hybrid-v1.0",
    }


def test_valid_match_returns_explanation(client, valid_payload):
    response = client.post("/api/v1/match", json=valid_payload)

    assert response.status_code == 200

    body = response.json()
    assert 0 <= body["score"] <= 100
    assert "python" in body["matched_required"]
    assert "fastapi" in body["matched_required"]
    assert body["missing_required"] == []
    assert body["model_version"] == "hybrid-v1.0"
    assert body["latency_ms"] >= 0
    assert body["request_id"].startswith("req_")


def test_missing_required_skill_is_reported(client, valid_payload):
    valid_payload["required_skills"] = [
        "python",
        "fastapi",
        "sql",
        "docker",
        "pytorch",
    ]

    response = client.post("/api/v1/match", json=valid_payload)

    assert response.status_code == 200
    body = response.json()
    assert "pytorch" in body["missing_required"]
    assert "pytorch" not in body["matched_required"]


@pytest.mark.parametrize(
    "changes",
    [
        {"candidate_years_exp": -1},
        {"candidate_years_exp": "1.5"},
        {"candidate_years_exp": True},
        {"candidate_resume": ""},
        {"candidate_resume": "   "},
        {"job_title": " "},
        {"required_skills": ["python", ""]},
        {"unexpected_field": "not allowed"},
    ],
)
def test_invalid_payload_returns_422(client, valid_payload, changes):
    valid_payload.update(changes)

    response = client.post("/api/v1/match", json=valid_payload)

    assert response.status_code == 422


def test_resume_over_50_kib_returns_422(client, valid_payload):
    valid_payload["candidate_resume"] = "é" * 25_601

    response = client.post("/api/v1/match", json=valid_payload)

    assert response.status_code == 422


def test_more_than_100_combined_skills_returns_422(client, valid_payload):
    valid_payload["required_skills"] = [f"required-{i}" for i in range(51)]
    valid_payload["preferred_skills"] = [f"preferred-{i}" for i in range(50)]

    response = client.post("/api/v1/match", json=valid_payload)

    assert response.status_code == 422


def test_empty_required_skills_are_allowed(client, valid_payload):
    valid_payload["required_skills"] = []

    response = client.post("/api/v1/match", json=valid_payload)

    assert response.status_code == 200
    assert response.json()["matched_required"] == []
    assert response.json()["missing_required"] == []
