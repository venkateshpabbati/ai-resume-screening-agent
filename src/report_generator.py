"""Report Generator module for JSON, readable Markdown, and side-by-side comparison views."""

from __future__ import annotations

import json
from typing import List

import pandas as pd

from src.schemas import ScreeningReport


def report_to_json(report: ScreeningReport, indent: int = 2) -> str:
    """Serialize a ScreeningReport to structured JSON."""
    return json.dumps(report.model_dump(mode="json"), indent=indent, ensure_ascii=False)


def reports_bundle_to_json(reports: List[ScreeningReport], indent: int = 2) -> str:
    """Serialize multiple screening reports together for export."""
    payload = {
        "report_count": len(reports),
        "role_title": reports[0].role_title if reports else "",
        "human_review_required": True,
        "candidates": [r.model_dump(mode="json") for r in reports],
    }
    return json.dumps(payload, indent=indent, ensure_ascii=False)


def report_to_markdown(report: ScreeningReport) -> str:
    """Render an individual human-readable Markdown screening report."""
    lines: List[str] = [
        f"# Candidate Screening Report: {report.candidate_name}",
        "",
        f"- **Role:** {report.role_title}",
        f"- **Source File:** `{report.filename}`",
        f"- **Illustrative Weighted Score:** **{report.score_breakdown.total_score:.1f} / 100**",
        f"- **Evidence Branch:** {report.decision_branch_taken}",
        f"- **Experience Stated / Inferred:** "
        f"{f'{report.stated_years_experience:g} years' if report.stated_years_experience is not None else 'Not evidenced / Unclear'}",
        f"- **Analysis Mode:** `{report.analysis_mode}`",
        f"- **Recruiter Review Status:** {report.recruiter_review.decision}",
        "",
        "## AI Summary (For Human Recruiter Review)",
        report.ai_summary,
        "",
        "## Score Breakdown",
        f"Formula: `{report.score_breakdown.formula_explanation}`",
        "",
        "| Criterion | Raw Score | Weight (Norm.) | Weighted Contribution | Rationale |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for c in report.score_breakdown.criteria:
        lines.append(
            f"| {c.criterion_label} | {c.raw_score:.1f} | {c.normalized_weight_pct:.1f}% | "
            f"{c.weighted_contribution:.2f} | {c.rationale} |"
        )

    lines.extend(["", "## Skill & Evidence Assessment"])
    for item in report.skill_evidence:
        quote_str = f" — *\"{item.evidence_quotes[0]}\"*" if item.evidence_quotes else ""
        lines.append(
            f"- **{item.criterion}** ({item.priority.value}): `{item.status.value}`{quote_str}"
        )

    lines.extend(["", "## Identified Gaps & Insufficient Information"])
    if report.identified_gaps:
        lines.append("### Limited Evidence")
        for g in report.identified_gaps:
            lines.append(f"- {g}")
    if report.unclear_or_missing_items:
        lines.append("### Not Evidenced / Insufficient Information")
        for m in report.unclear_or_missing_items:
            lines.append(f"- {m}")
    if not report.identified_gaps and not report.unclear_or_missing_items:
        lines.append("- No major evidence gaps identified across configured criteria.")

    if report.follow_up_questions:
        lines.extend(["", "## Suggested Recruiter Follow-Up Questions"])
        for q in report.follow_up_questions:
            lines.append(f"- {q}")

    if report.recruiter_review.notes:
        lines.extend(
            [
                "",
                "## Recruiter Notes",
                f"- **Reviewer:** {report.recruiter_review.reviewer_name or 'Unspecified'}",
                f"- **Decision:** {report.recruiter_review.decision}",
                f"- **Notes:** {report.recruiter_review.notes}",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            f"> **Responsible AI Notice:** {report.responsible_ai_audit.disclaimer}",
        ]
    )
    return "\n".join(lines)


def build_comparison_dataframe(reports: List[ScreeningReport]) -> pd.DataFrame:
    """Create a side-by-side comparison DataFrame matching Section 9 of the assignment."""
    rows = []
    for r in sorted(reports, key=lambda x: x.score_breakdown.total_score, reverse=True):
        crit_map = {c.criterion_key: c.raw_score for c in r.score_breakdown.criteria}
        strengths_short = ", ".join(
            s.replace("Duty: ", "").replace("Certification: ", "")
            for s in r.identified_strengths[:5]
        ) or "Limited matches"

        gap_labels: List[str] = []
        for g in r.identified_gaps[:2]:
            gap_labels.append(g.split("(")[0].strip() + " (limited)")
        for m in r.unclear_or_missing_items[:2]:
            gap_labels.append(m.split("(")[0].strip() + " (not evidenced)")
        gap_summary = "; ".join(gap_labels) if gap_labels else "No major gaps flagged"

        rows.append(
            {
                "Candidate": r.candidate_name,
                "Score": round(r.score_breakdown.total_score, 1),
                "Experience (yrs)": (
                    f"{r.stated_years_experience:g}"
                    if r.stated_years_experience is not None
                    else "Not stated"
                ),
                "Evidence Sufficient": "Yes" if r.evidence_sufficient else "No / Unclear",
                "Technical Skills": crit_map.get("technical_skills", 0.0),
                "Relevant Experience": crit_map.get("relevant_experience", 0.0),
                "Project Experience": crit_map.get("project_experience", 0.0),
                "Role Alignment": crit_map.get("role_alignment", 0.0),
                "Certifications": crit_map.get("relevant_certifications", 0.0),
                "Evidence Highlights": strengths_short,
                "Gap / Limitation": gap_summary,
                "Recruiter Status": r.recruiter_review.decision,
                "File": r.filename,
            }
        )
    return pd.DataFrame(rows)
