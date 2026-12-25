"""Canonical skill extraction with punctuation-aware matching."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_+#.])"
_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_+#.])"


@dataclass(frozen=True)
class SkillAlias:
    """A compiled alias mapped to its canonical skill."""

    canonical_skill: str
    alias: str
    pattern: re.Pattern[str]


def _taxonomy_path() -> Path:
    """Return the repository taxonomy file path."""
    return Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"


@lru_cache(maxsize=1)
def _load_aliases() -> tuple[SkillAlias, ...]:
    """Load, validate, and compile aliases from the taxonomy."""
    path = _taxonomy_path()

    if not path.is_file():
        raise FileNotFoundError(f"Skill taxonomy not found: {path}")

    taxonomy = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(taxonomy, dict):
        raise ValueError("Taxonomy must be a JSON object.")

    aliases = []
    alias_owners: dict[str, str] = {}

    for canonical_skill, raw_aliases in taxonomy.items():
        if not isinstance(canonical_skill, str) or not canonical_skill.strip():
            raise ValueError("Canonical skill names must be non-empty strings.")

        if not isinstance(raw_aliases, list) or not raw_aliases:
            raise ValueError(
                f"Aliases for {canonical_skill!r} must be a non-empty list."
            )

        for raw_alias in raw_aliases:
            if not isinstance(raw_alias, str) or not raw_alias.strip():
                raise ValueError(
                    f"Invalid alias for canonical skill {canonical_skill!r}."
                )

            alias = raw_alias.strip()
            normalized_alias = alias.casefold()
            existing_owner = alias_owners.get(normalized_alias)

            if existing_owner and existing_owner != canonical_skill:
                raise ValueError(
                    f"Alias {alias!r} maps to both "
                    f"{existing_owner!r} and {canonical_skill!r}."
                )

            alias_owners[normalized_alias] = canonical_skill

            pattern = re.compile(
                _BOUNDARY_LEFT + re.escape(alias) + _BOUNDARY_RIGHT,
                flags=re.IGNORECASE,
            )

            aliases.append(
                SkillAlias(
                    canonical_skill=canonical_skill,
                    alias=alias,
                    pattern=pattern,
                )
            )

    aliases.sort(
        key=lambda item: (-len(item.alias), item.alias.casefold())
    )
    return tuple(aliases)


def extract_skills(text: str) -> dict[str, list[str]]:
    """Extract unique canonical skills and original matched aliases."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not text.strip():
        return {
            "canonical_skills": [],
            "matched_aliases": [],
        }

    canonical_skills = set()
    matched_aliases: dict[str, str] = {}
    occupied_spans: list[tuple[int, int]] = []

    for skill_alias in _load_aliases():
        for match in skill_alias.pattern.finditer(text):
            start, end = match.span()

            overlaps = any(
                start < occupied_end and end > occupied_start
                for occupied_start, occupied_end in occupied_spans
            )
            if overlaps:
                continue

            occupied_spans.append((start, end))
            canonical_skills.add(skill_alias.canonical_skill)

            matched = match.group(0)
            key = matched.casefold()
            matched_aliases[key] = min(
                matched,
                matched_aliases.get(key, matched),
            )

    return {
        "canonical_skills": sorted(canonical_skills),
        "matched_aliases": sorted(
            matched_aliases.values(),
            key=lambda value: (value.casefold(), value),
        ),
    }
