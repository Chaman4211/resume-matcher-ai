"""FastAPI application exposing the hybrid resume matcher."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator
from sklearn.feature_extraction.text import TfidfVectorizer

from matcher.ranking.hybrid_matcher import HybridMatcher
from matcher.taxonomy.normalizer import extract_skills


MODEL_VERSION = "hybrid-v1.0"
MAX_RESUME_BYTES = 50 * 1024
MAX_TOTAL_SKILLS = 100

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "configs" / "hybrid_matcher.json"
TAXONOMY_PATH = PROJECT_ROOT / "data" / "taxonomy.json"


class MatchRequest(BaseModel):
    """Validated resume matching request."""

    model_config = ConfigDict(strict=True, extra="forbid")

    candidate_resume: Annotated[str, Field(min_length=1)]
    candidate_years_exp: Annotated[FiniteFloat, Field(ge=0, le=60)]
    job_title: Annotated[str, Field(min_length=1, max_length=200)]
    required_skills: list[Annotated[str, Field(min_length=1, max_length=80)]]
    preferred_skills: list[Annotated[str, Field(min_length=1, max_length=80)]]

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_size(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Candidate resume cannot be blank.")

        if len(value.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError("Candidate resume cannot exceed 50 KiB.")

        return value

    @field_validator("job_title")
    @classmethod
    def validate_job_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Job title cannot be blank.")
        return value

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def validate_skill_names(cls, skills: list[str]) -> list[str]:
        if any(not skill.strip() for skill in skills):
            raise ValueError("Skills cannot contain blank values.")
        return skills

    @model_validator(mode="after")
    def validate_total_skills(self) -> "MatchRequest":
        total = len(self.required_skills) + len(self.preferred_skills)
        if total > MAX_TOTAL_SKILLS:
            raise ValueError("Required and preferred skills cannot exceed 100 combined.")
        return self


class MatchResponse(BaseModel):
    """Explainable match response."""

    score: float
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float
    request_id: str


class HealthResponse(BaseModel):
    """Service health response."""

    status: str
    model_version: str


def load_similarity_vectorizer() -> TfidfVectorizer:
    """Fit a stable TF-IDF vocabulary from the project's skill taxonomy."""
    taxonomy = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    corpus = [
        alias
        for aliases in taxonomy.values()
        for alias in aliases
    ]

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        stop_words="english",
    )
    vectorizer.fit(corpus)
    return vectorizer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load reusable matching resources once when the service starts."""
    extract_skills("Python")
    vectorizer = load_similarity_vectorizer()
    app.state.matcher = HybridMatcher(
        CONFIG_PATH,
        similarity_vectorizer=vectorizer,
    )
    app.state.model_version = MODEL_VERSION
    yield


app = FastAPI(
    title="Resume Matcher API",
    description="Explainable resume-to-job matching using a configurable hybrid scorer.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.get("/healthz", response_model=HealthResponse, tags=["Health"])
async def healthz(request: Request) -> HealthResponse:
    """Report service health and the loaded matcher version."""
    return HealthResponse(
        status="ok",
        model_version=request.app.state.model_version,
    )


@app.post(
    "/api/v1/match",
    response_model=MatchResponse,
    tags=["Matching"],
    summary="Match a candidate resume against a job",
)
async def match_resume(
    payload: MatchRequest,
    request: Request,
) -> MatchResponse:
    """Return a hybrid match score and required-skill explanation."""
    started = perf_counter()

    job_description = " ".join(
        [
            payload.job_title,
            *payload.required_skills,
            *payload.preferred_skills,
        ]
    )

    result = request.app.state.matcher.score(
        resume_text=payload.candidate_resume,
        job_description=job_description,
        required_skills=payload.required_skills,
        preferred_skills=payload.preferred_skills,
        candidate_years=float(payload.candidate_years_exp),
        required_years=0.0,
    )

    latency_ms = (perf_counter() - started) * 1000

    return MatchResponse(
        score=result.final_score,
        matched_required=list(result.matched_required_skills),
        missing_required=list(result.missing_required_skills),
        model_version=request.app.state.model_version,
        latency_ms=round(latency_ms, 3),
        request_id=f"req_{uuid4().hex[:12]}",
    )
