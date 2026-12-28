"""Explainable hybrid resume-to-job ranking."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.normalizer import extract_skills


@dataclass(frozen=True)
class MatchResult:
    """Detailed ranking result for one resume and job description."""

    final_score: float
    mandatory_skill_coverage: float
    preferred_skill_coverage: float
    text_similarity_cosine: float
    experience_alignment: float
    matched_required_skills: tuple[str, ...]
    missing_required_skills: tuple[str, ...]
    matched_preferred_skills: tuple[str, ...]
    component_scores: dict[str, float]


class HybridMatcher:
    """Combine skill coverage, text similarity, and experience alignment."""

    REQUIRED_WEIGHTS = {
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    }

    def __init__(
        self,
        config_path: str | Path,
        similarity_vectorizer: TfidfVectorizer | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config = self._load_config(self.config_path)
        self.weights = self.config["weights"]
        self.guardrails = self.config["guardrails"]
        self.similarity_vectorizer = similarity_vectorizer

    @classmethod
    def _load_config(cls, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Matcher configuration not found: {path}")

        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Configuration must be a JSON object.")

        weights = config.get("weights")
        guardrails = config.get("guardrails")

        if not isinstance(weights, dict) or set(weights) != cls.REQUIRED_WEIGHTS:
            raise ValueError("Configuration must define exactly the four required weights.")

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and 0 <= value <= 1
            for value in weights.values()
        ):
            raise ValueError(
                "Weights must be finite numeric values between 0 and 1."
            )

        if abs(sum(weights.values()) - 1.0) > 1e-9:
            raise ValueError("Matcher weights must sum to 1.0.")

        if not isinstance(guardrails, dict):
            raise ValueError("Configuration must define guardrails.")

        minimum = guardrails.get("minimum_mandatory_coverage")
        maximum = guardrails.get("maximum_score_below_minimum")

        if (
            not isinstance(minimum, (int, float))
            or isinstance(minimum, bool)
            or not math.isfinite(minimum)
            or not 0 <= minimum <= 1
        ):
            raise ValueError(
                "Minimum mandatory coverage must be a finite number between 0 and 1."
            )

        if (
            not isinstance(maximum, (int, float))
            or isinstance(maximum, bool)
            or not math.isfinite(maximum)
            or not 0 <= maximum <= 100
        ):
            raise ValueError(
                "Maximum guarded score must be a finite number between 0 and 100."
            )

        return config

    @staticmethod
    def _coverage(required: set[str], available: set[str]) -> float:
        if not required:
            return 1.0
        return len(required & available) / len(required)

    def _cosine_similarity(
        self,
        resume_text: str,
        job_description: str,
    ) -> float:
        if not resume_text.strip() or not job_description.strip():
            return 0.0

        try:
            if self.similarity_vectorizer is None:
                matrix = TfidfVectorizer(
                    sublinear_tf=True,
                    ngram_range=(1, 2),
                    stop_words="english",
                ).fit_transform([resume_text, job_description])
            else:
                matrix = self.similarity_vectorizer.transform(
                    [resume_text, job_description]
                )
        except ValueError as exc:
            if "empty vocabulary" in str(exc).lower():
                return 0.0
            raise

        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])

    @staticmethod
    def _experience_alignment(candidate_years: float, required_years: float) -> float:
        for value in (candidate_years, required_years):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
            ):
                raise TypeError("Experience years must be finite numbers.")

            if not math.isfinite(value):
                raise ValueError("Experience years must be finite.")

        if candidate_years < 0 or required_years < 0:
            raise ValueError("Experience years cannot be negative.")

        if required_years == 0:
            return 1.0

        return min(candidate_years / required_years, 1.0)

    def score(
        self,
        *,
        resume_text: str,
        job_description: str,
        required_skills: list[str],
        preferred_skills: list[str],
        candidate_years: float,
        required_years: float,
    ) -> MatchResult:
        """Score a resume against a job and return component explanations."""
        if not isinstance(resume_text, str) or not isinstance(job_description, str):
            raise TypeError("Resume and job description must be strings.")

        if not isinstance(required_skills, list):
            raise TypeError("Required skills must be a list.")

        if not isinstance(preferred_skills, list):
            raise TypeError("Preferred skills must be a list.")

        if not all(
            isinstance(skill, str) and skill.strip()
            for skill in required_skills
        ):
            raise ValueError("Required skills must contain non-empty strings.")

        if not all(
            isinstance(skill, str) and skill.strip()
            for skill in preferred_skills
        ):
            raise ValueError("Preferred skills must contain non-empty strings.")

        resume_skills = set(extract_skills(resume_text)["canonical_skills"])
        required = {
            skill.strip().casefold() for skill in required_skills
        }
        preferred = {
            skill.strip().casefold() for skill in preferred_skills
        }

        matched_required = required & resume_skills
        missing_required = required - resume_skills
        matched_preferred = preferred & resume_skills

        mandatory_coverage = self._coverage(required, resume_skills)
        preferred_coverage = self._coverage(preferred, resume_skills)
        text_similarity = self._cosine_similarity(resume_text, job_description)
        experience_alignment = self._experience_alignment(
            candidate_years,
            required_years,
        )

        components = {
            "mandatory_skill_coverage": mandatory_coverage,
            "preferred_skill_coverage": preferred_coverage,
            "text_similarity_cosine": text_similarity,
            "experience_alignment": experience_alignment,
        }

        raw_score = sum(
            self.weights[name] * value
            for name, value in components.items()
        ) * 100

        if mandatory_coverage < self.guardrails["minimum_mandatory_coverage"]:
            raw_score = min(
                raw_score,
                self.guardrails["maximum_score_below_minimum"],
            )

        return MatchResult(
            final_score=round(max(0.0, min(raw_score, 100.0)), 4),
            mandatory_skill_coverage=round(mandatory_coverage, 4),
            preferred_skill_coverage=round(preferred_coverage, 4),
            text_similarity_cosine=round(text_similarity, 4),
            experience_alignment=round(experience_alignment, 4),
            matched_required_skills=tuple(sorted(matched_required)),
            missing_required_skills=tuple(sorted(missing_required)),
            matched_preferred_skills=tuple(sorted(matched_preferred)),
            component_scores={
                name: round(value * 100, 4)
                for name, value in components.items()
            },
        )
