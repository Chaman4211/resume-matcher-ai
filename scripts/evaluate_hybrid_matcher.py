"""Compare keyword-overlap and hybrid ranking on the golden benchmark."""

import json
import math
from collections import defaultdict
from pathlib import Path

from matcher.ranking.hybrid_matcher import HybridMatcher
from matcher.taxonomy.normalizer import extract_skills

BENCHMARK_PATH = Path("data/evaluation/golden_eval.jsonl")
CONFIG_PATH = Path("configs/hybrid_matcher.json")
RESULTS_PATH = Path("data/evaluation/results.json")
RELEVANCE_THRESHOLD = 2
TOP_K_PRECISION = 5
TOP_K_NDCG = 10


def load_records():
    records = [
        json.loads(line)
        for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("The golden benchmark contains no records.")

    required_fields = {
        "pair_id", "job_id", "candidate_id", "role_family",
        "resume_text", "job_description", "required_skills",
        "preferred_skills", "candidate_years_experience",
        "required_years_experience", "relevance",
    }

    for index, record in enumerate(records, start=1):
        missing = required_fields - record.keys()
        if missing:
            raise ValueError(
                f"Record {index} is missing fields: {sorted(missing)}"
            )
        relevance = record["relevance"]
        if (
            isinstance(relevance, bool)
            or not isinstance(relevance, int)
            or relevance not in range(4)
        ):
            raise ValueError(f"Invalid relevance label in record {index}.")

    return records


def keyword_overlap_score(record):
    """Score the fraction of required canonical skills found in a resume."""
    required = set(record["required_skills"])
    if not required:
        return 100.0

    extracted = set(
        extract_skills(record["resume_text"])["canonical_skills"]
    )
    return 100.0 * len(required & extracted) / len(required)


def precision_at_k(ranked_records, k=TOP_K_PRECISION):
    top_records = ranked_records[:k]
    if len(top_records) != k:
        raise ValueError(f"Expected at least {k} candidates per job.")
    relevant = sum(
        record["relevance"] >= RELEVANCE_THRESHOLD
        for record in top_records
    )
    return relevant / k


def ndcg_at_k(ranked_records, k=TOP_K_NDCG):
    def dcg(labels):
        return sum(
            (2 ** relevance - 1) / math.log2(rank + 1)
            for rank, relevance in enumerate(labels[:k], start=1)
        )

    actual = [record["relevance"] for record in ranked_records]
    ideal = sorted(actual, reverse=True)
    ideal_dcg = dcg(ideal)

    if ideal_dcg == 0:
        return 0.0

    return dcg(actual) / ideal_dcg


def evaluate_groups(records, score_by_pair):
    jobs = defaultdict(list)
    for record in records:
        jobs[record["job_id"]].append(record)

    per_job = {}
    rankings = {}

    for job_id, job_records in sorted(jobs.items()):
        ranked = sorted(
            job_records,
            key=lambda record: (
                -score_by_pair[record["pair_id"]],
                record["candidate_id"],
            ),
        )

        rankings[job_id] = [
            {
                "candidate_id": record["candidate_id"],
                "relevance": record["relevance"],
                "score": round(score_by_pair[record["pair_id"]], 4),
                "rank": rank,
            }
            for rank, record in enumerate(ranked, start=1)
        ]

        per_job[job_id] = {
            "role_family": job_records[0]["role_family"],
            "precision_at_5": precision_at_k(ranked),
            "ndcg_at_10": ndcg_at_k(ranked),
        }

    return per_job, rankings


def summarize(per_job):
    return {
        "precision_at_5": sum(
            result["precision_at_5"] for result in per_job.values()
        ) / len(per_job),
        "ndcg_at_10": sum(
            result["ndcg_at_10"] for result in per_job.values()
        ) / len(per_job),
    }


def family_summaries(per_job):
    grouped = defaultdict(dict)
    for job_id, result in per_job.items():
        grouped[result["role_family"]][job_id] = result

    return {
        family: summarize(results)
        for family, results in sorted(grouped.items())
    }


def main():
    records = load_records()
    matcher = HybridMatcher(CONFIG_PATH)

    keyword_scores = {}
    hybrid_scores = {}
    hybrid_details = {}

    for record in records:
        pair_id = record["pair_id"]
        keyword_scores[pair_id] = keyword_overlap_score(record)

        result = matcher.score(
            resume_text=record["resume_text"],
            job_description=record["job_description"],
            required_skills=record["required_skills"],
            preferred_skills=record["preferred_skills"],
            candidate_years=record["candidate_years_experience"],
            required_years=record["required_years_experience"],
        )

        hybrid_scores[pair_id] = result.final_score
        hybrid_details[pair_id] = {
            "mandatory_skill_coverage": result.mandatory_skill_coverage,
            "preferred_skill_coverage": result.preferred_skill_coverage,
            "text_similarity_cosine": result.text_similarity_cosine,
            "experience_alignment": result.experience_alignment,
            "component_scores": result.component_scores,
            "matched_required_skills": list(result.matched_required_skills),
            "missing_required_skills": list(result.missing_required_skills),
            "matched_preferred_skills": list(result.matched_preferred_skills),
        }

    keyword_jobs, keyword_rankings = evaluate_groups(records, keyword_scores)
    hybrid_jobs, hybrid_rankings = evaluate_groups(records, hybrid_scores)

    keyword_summary = summarize(keyword_jobs)
    hybrid_summary = summarize(hybrid_jobs)

    diagnostics = {}
    for record in records:
        pair_id = record["pair_id"]
        job_id = record["job_id"]
        diagnostics.setdefault(job_id, {})[record["candidate_id"]] = {
            "relevance": record["relevance"],
            "keyword_baseline_score": round(keyword_scores[pair_id], 4),
            "hybrid_score": hybrid_scores[pair_id],
            **hybrid_details[pair_id],
        }

    results = {
        "benchmark": str(BENCHMARK_PATH),
        "record_count": len(records),
        "job_count": len(keyword_jobs),
        "methodology": {
            "baseline": (
                "Canonical required-skill overlap: matched required skills "
                "divided by total required skills."
            ),
            "hybrid": "Configured HybridMatcher weighted score with guardrail.",
            "precision_at_5_relevance_threshold": RELEVANCE_THRESHOLD,
            "ndcg_at_10_gain": "2^relevance - 1",
            "aggregation": "Macro average across job queries.",
            "tie_break": "candidate_id ascending",
            "weight_tuning": "No benchmark-based weight tuning performed.",
        },
        "overall": {
            "keyword_baseline": keyword_summary,
            "hybrid": hybrid_summary,
            "delta_hybrid_minus_baseline": {
                metric: hybrid_summary[metric] - keyword_summary[metric]
                for metric in keyword_summary
            },
        },
        "by_role_family": {
            "keyword_baseline": family_summaries(keyword_jobs),
            "hybrid": family_summaries(hybrid_jobs),
        },
        "per_job": {
            "keyword_baseline": keyword_jobs,
            "hybrid": hybrid_jobs,
        },
        "rankings": {
            "keyword_baseline": keyword_rankings,
            "hybrid": hybrid_rankings,
        },
        "candidate_diagnostics": diagnostics,
    }

    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Benchmark records: {len(records)}")
    print(f"Job queries: {len(keyword_jobs)}")
    print()
    print(f"{'Method':<20} {'Precision@5':>14} {'NDCG@10':>12}")
    print("-" * 48)

    for name, summary in (
        ("Keyword baseline", keyword_summary),
        ("Hybrid matcher", hybrid_summary),
    ):
        print(
            f"{name:<20} "
            f"{summary['precision_at_5']:>13.4f} "
            f"{summary['ndcg_at_10']:>12.4f}"
        )

    print()
    print("Hybrid minus baseline:")
    for metric, delta in results["overall"]["delta_hybrid_minus_baseline"].items():
        print(f"  {metric}: {delta:+.4f}")

    print()
    print("Results by role family:")
    for family in sorted(results["by_role_family"]["hybrid"]):
        baseline = results["by_role_family"]["keyword_baseline"][family]
        hybrid = results["by_role_family"]["hybrid"][family]
        print(f"  {family}")
        print(
            f"    Precision@5: {baseline['precision_at_5']:.4f} -> "
            f"{hybrid['precision_at_5']:.4f}"
        )
        print(
            f"    NDCG@10:     {baseline['ndcg_at_10']:.4f} -> "
            f"{hybrid['ndcg_at_10']:.4f}"
        )

    print(f"\nSaved detailed results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
