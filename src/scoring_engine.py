"""Configurable Weighted Scoring Engine (Section 7 of assignment specification).

Default weights:
- Technical Skills: 40%
- Relevant Experience: 25%
- Project Experience: 15%
- Role Alignment: 15%
- Relevant Certifications: 5%

Weights are normalized automatically if a recruiter adjusts them to sum != 100%.
Every score includes its exact mathematical contribution and rationale.
"""

from __future__ import annotations

from typing import List

from src.schemas import CriterionScore, ModuleResult, ScoreBreakdown, ScoringWeights

CRITERION_LABELS = {
    "technical_skills": "Technical Skills",
    "relevant_experience": "Relevant Experience",
    "project_experience": "Project Experience",
    "role_alignment": "Role Alignment",
    "relevant_certifications": "Relevant Certifications",
}


def _avg_scores(items, default: float = 40.0) -> float:
    if not items:
        return default
    return round(sum(i.score_0_to_100 for i in items) / len(items), 1)


def calculate_weighted_score(
    weights: ScoringWeights,
    skill_result: ModuleResult,
    experience_result: ModuleResult,
    requirement_result: ModuleResult,
) -> ScoreBreakdown:
    """Compute a transparent, explainable weighted score from the 3 parallel modules."""
    raw_weights = weights.as_dict()
    norm_weights = weights.normalized()

    exp_duration_items = [i for i in experience_result.items if i.category == "experience"]
    project_items = [i for i in experience_result.items if i.category == "project"]
    role_items = [i for i in requirement_result.items if i.category == "responsibility"]
    cert_items = [i for i in requirement_result.items if i.category == "certification"]

    criterion_raw = {
        "technical_skills": round(skill_result.raw_score, 1),
        "relevant_experience": _avg_scores(exp_duration_items, default=35.0),
        "project_experience": _avg_scores(project_items, default=30.0),
        "role_alignment": _avg_scores(role_items, default=50.0),
        "relevant_certifications": _avg_scores(cert_items, default=40.0),
    }

    rationales = {
        "technical_skills": f"Derived from {len(skill_result.items)} essential/desirable skill checks.",
        "relevant_experience": (
            exp_duration_items[0].explanation
            if exp_duration_items
            else "No experience duration item evaluated."
        ),
        "project_experience": (
            project_items[0].explanation
            if project_items
            else "No project implementation item evaluated."
        ),
        "role_alignment": f"Average alignment across {len(role_items)} job responsibility criteria.",
        "relevant_certifications": f"Evaluated across {len(cert_items)} certification criteria.",
    }

    criteria_scores: List[CriterionScore] = []
    formula_terms: List[str] = []
    total = 0.0

    for key in [
        "technical_skills",
        "relevant_experience",
        "project_experience",
        "role_alignment",
        "relevant_certifications",
    ]:
        cw = round(raw_weights[key], 1)
        nw = round(norm_weights[key], 2)
        rs = criterion_raw[key]
        contrib = round(rs * (nw / 100.0), 2)
        total += contrib
        criteria_scores.append(
            CriterionScore(
                criterion_key=key,
                criterion_label=CRITERION_LABELS[key],
                configured_weight_pct=cw,
                normalized_weight_pct=nw,
                raw_score=rs,
                weighted_contribution=contrib,
                rationale=rationales[key],
            )
        )
        formula_terms.append(f"({rs:.1f} × {nw:.1f}%)")

    total_clamped = round(max(0.0, min(100.0, total)), 1)
    formula = " + ".join(formula_terms) + f" = {total_clamped:.1f} / 100"

    return ScoreBreakdown(
        total_score=total_clamped,
        formula_explanation=formula,
        criteria=criteria_scores,
    )
