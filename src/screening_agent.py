"""AI Screening Agent orchestrator implementing the full assignment workflow.

Architecture (Page 2):
  Resume Parser + Job Description Analyzer -> AI Screening Agent
    -> 3 Parallel Evaluation Modules (ThreadPoolExecutor):
         1. Skill Matching
         2. Experience Analysis
         3. Requirement Evaluation
    -> Decision Diamond: "Evidence Sufficient?"
         - Yes: Compare Evidence Against Requirements
         - No / Unclear: Flag Missing / Unclear Evidence
    -> Reconvergence -> Weighted Scoring Engine -> Report Generator -> Recruiter Review
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

from src.agent_tools import (
    analyze_experience_module,
    evaluate_requirements_module,
    evaluate_skills_module,
    flag_missing_or_unclear_evidence,
)
from src.llm_client import GeminiClientWrapper
from src.responsible_ai import build_responsible_ai_audit, sanitize_neutral_summary
from src.schemas import (
    AnalyzedJobDescription,
    EvidenceItem,
    EvidenceStatus,
    ParsedResume,
    RequirementPriority,
    ScoringWeights,
    ScreeningReport,
    WorkflowStep,
)
from src.scoring_engine import calculate_weighted_score


def _build_local_summary_and_questions(
    role_title: str,
    strengths: List[str],
    limited_gaps: List[str],
    missing_info: List[str],
    total_score: float,
    stated_years: Optional[float],
) -> Tuple[str, List[str]]:
    parts: List[str] = []
    if strengths:
        top_strengths = ", ".join(strengths[:5])
        parts.append(
            f"The resume demonstrates relevant evidence for {top_strengths}."
        )
    else:
        parts.append(
            "Only limited explicit evidence matching the job description was found in the submitted resume."
        )

    if stated_years is not None:
        parts.append(f"Approximately {stated_years:g} years of experience are stated or inferred.")
    else:
        parts.append("Total relevant experience duration could not be verified from the text.")

    if limited_gaps:
        parts.append(
            f"Limited evidence was noted for {len(limited_gaps)} area(s), warranting clarification."
        )
    if missing_info:
        parts.append(
            f"{len(missing_info)} requirement(s) are marked 'Not evidenced / Insufficient information' "
            "(absence of mention does not confirm lack of skill)."
        )

    parts.append(
        f"Based only on the information provided (weighted score {total_score:.1f}/100 for {role_title}), "
        "this profile is ready for human recruiter review."
    )

    questions: List[str] = []
    for item in (limited_gaps + missing_info)[:4]:
        crit = item.split("(")[0].strip().replace("Duty: ", "").replace("Certification: ", "")
        questions.append(
            f"Can you share concrete hands-on experience or project examples related to {crit}?"
        )
    if not questions:
        questions.append(
            "Which recent production project best reflects your depth across the core role responsibilities?"
        )
    if stated_years is None:
        questions.append(
            "Could you confirm your total years of directly relevant experience for this role?"
        )

    return " ".join(parts), questions[:5]


def screen_candidate(
    resume: ParsedResume,
    jd: AnalyzedJobDescription,
    weights: Optional[ScoringWeights] = None,
    llm_client: Optional[GeminiClientWrapper] = None,
    redact_pii: bool = True,
    evidence_threshold: float = 0.65,
) -> ScreeningReport:
    """Run the end-to-end AI Screening Agent workflow for one candidate resume."""
    weights = weights or ScoringWeights()
    trace: List[WorkflowStep] = []

    # Step 1: Ingestion & JD Analysis trace
    trace.append(
        WorkflowStep(
            step_id="extract_resume",
            stage="Extract Resume Text",
            status="completed",
            detail=(
                f"Parsed '{resume.filename}' ({resume.page_count} page(s)) via {resume.parser_used}; "
                f"extracted {len(resume.raw_text)} characters."
            ),
        )
    )
    trace.append(
        WorkflowStep(
            step_id="analyze_jd",
            stage="Analyze Job Requirements & Criteria",
            status="completed",
            detail=(
                f"Role: {jd.role_title} | Essential skills: {len(jd.essential_skills)}, "
                f"Desirable: {len(jd.desirable_skills)}, Responsibilities: {len(jd.responsibilities)}."
            ),
        )
    )

    # Step 2: Parallel execution of the 3 evaluation modules (architecture diagram page 2)
    t_par = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        fut_skills = executor.submit(evaluate_skills_module, resume, jd)
        fut_exp = executor.submit(analyze_experience_module, resume, jd)
        fut_req = executor.submit(evaluate_requirements_module, resume, jd)
        skill_res = fut_skills.result()
        exp_res = fut_exp.result()
        req_res = fut_req.result()
    par_ms = (time.perf_counter() - t_par) * 1000.0

    trace.append(
        WorkflowStep(
            step_id="parallel_eval",
            stage="Evaluate Candidate Evidence (3 Parallel Modules)",
            status="completed",
            detail=(
                f"Skill Matching ({skill_res.raw_score:.1f}), "
                f"Experience Analysis ({exp_res.raw_score:.1f}), "
                f"Requirement Evaluation ({req_res.raw_score:.1f})."
            ),
            duration_ms=round(par_ms, 2),
        )
    )

    all_items: List[EvidenceItem] = skill_res.items + exp_res.items + req_res.items

    # Step 3: Decision Diamond — "Evidence Sufficient?"
    essential_items = [i for i in all_items if i.priority == RequirementPriority.ESSENTIAL]
    evidenced_essential = [
        i
        for i in essential_items
        if i.status in {EvidenceStatus.STRONG_EVIDENCE, EvidenceStatus.EVIDENCE_FOUND}
    ]
    coverage_ratio = (
        len(evidenced_essential) / len(essential_items) if essential_items else 0.0
    )
    has_missing_essential = any(
        i.status == EvidenceStatus.NOT_EVIDENCED for i in essential_items
    )
    evidence_sufficient = (
        coverage_ratio >= evidence_threshold
        and len(resume.raw_text.strip()) >= 120
        and not has_missing_essential
    )

    # Branching: parallel Yes / No-Unclear paths
    strengths = [
        i.criterion
        for i in all_items
        if i.status in {EvidenceStatus.STRONG_EVIDENCE, EvidenceStatus.EVIDENCE_FOUND}
    ]
    limited_gaps, missing_info = flag_missing_or_unclear_evidence(all_items)

    if evidence_sufficient:
        decision_branch = "Yes — Sufficient Evidence Found (Compare Evidence Against Requirements)"
        trace.append(
            WorkflowStep(
                step_id="decision_diamond",
                stage="Evidence Sufficient?",
                status="branched_yes",
                detail=(
                    f"Yes ({len(evidenced_essential)}/{len(essential_items)} essential criteria "
                    f"evidenced = {coverage_ratio*100:.0f}% coverage). Comparing evidence directly."
                ),
            )
        )
        trace.append(
            WorkflowStep(
                step_id="branch_yes",
                stage="Compare Evidence Against Requirements",
                status="completed",
                detail=(
                    f"Confirmed {len(strengths)} evidenced criteria; "
                    f"{len(limited_gaps)} limited and {len(missing_info)} non-essential missing item(s)."
                ),
            )
        )
    else:
        decision_branch = "No / Unclear — Insufficient Evidence (Flag Missing / Unclear Evidence)"
        trace.append(
            WorkflowStep(
                step_id="decision_diamond",
                stage="Evidence Sufficient?",
                status="branched_no",
                detail=(
                    f"No / Unclear ({len(evidenced_essential)}/{len(essential_items)} essential criteria "
                    f"evidenced = {coverage_ratio*100:.0f}% coverage). Flagging missing or unclear evidence."
                ),
            )
        )
        trace.append(
            WorkflowStep(
                step_id="branch_no",
                stage="Flag Missing / Unclear Evidence",
                status="flagged",
                detail=(
                    f"Flagged {len(missing_info)} 'Not evidenced / Insufficient information' "
                    f"item(s) and {len(limited_gaps)} limited-evidence gap(s)."
                ),
            )
        )

    # Step 4: Reconvergence -> Calculate Weighted Score
    score_breakdown = calculate_weighted_score(weights, skill_res, exp_res, req_res)
    trace.append(
        WorkflowStep(
            step_id="reconverge_score",
            stage="Reconverge & Calculate Weighted Score",
            status="reconverged",
            detail=f"Score: {score_breakdown.total_score:.1f} / 100 — {score_breakdown.formula_explanation}",
        )
    )

    # Step 5: Summary Synthesis (optional Gemini enhancement with strict Responsible AI sanitization)
    ai_summary, follow_ups = _build_local_summary_and_questions(
        role_title=jd.role_title,
        strengths=strengths,
        limited_gaps=limited_gaps,
        missing_info=missing_info,
        total_score=score_breakdown.total_score,
        stated_years=resume.stated_years_experience,
    )
    analysis_mode = jd.analysis_mode

    if llm_client and llm_client.is_available:
        digest_lines = [
            f"- {i.criterion}: {i.status.value} | Quotes: {i.evidence_quotes[:1]}"
            for i in all_items[:18]
        ]
        llm_narrative = llm_client.synthesize_narrative(
            role_title=jd.role_title,
            candidate_name=resume.candidate_name,
            score_total=score_breakdown.total_score,
            strengths=strengths[:8],
            gaps=limited_gaps[:6],
            missing_info=missing_info[:6],
            evidence_digest="\n".join(digest_lines),
        )
        if llm_narrative and llm_narrative.ai_summary:
            ai_summary = llm_narrative.ai_summary
            if llm_narrative.follow_up_questions:
                follow_ups = llm_narrative.follow_up_questions[:5]
            analysis_mode = f"gemini:{llm_client.model}"

    ai_summary = sanitize_neutral_summary(ai_summary)

    trace.append(
        WorkflowStep(
            step_id="generate_report",
            stage="Generate Screening Report",
            status="completed",
            detail=f"Structured JSON + readable report prepared ({analysis_mode}).",
        )
    )
    trace.append(
        WorkflowStep(
            step_id="recruiter_review",
            stage="Recruiter Review",
            status="completed",
            detail="Awaiting human recruiter review. No automated hiring or rejection decision made.",
        )
    )

    audit = build_responsible_ai_audit(
        redacted_categories=resume.redacted_items,
        excluded_jd_terms=jd.excluded_non_job_terms,
        redact_enabled=redact_pii,
    )

    return ScreeningReport(
        report_id=str(uuid.uuid4())[:8],
        candidate_name=resume.candidate_name,
        filename=resume.filename,
        role_title=jd.role_title,
        analysis_mode=analysis_mode,
        stated_years_experience=resume.stated_years_experience,
        score_breakdown=score_breakdown,
        evidence_sufficient=evidence_sufficient,
        decision_branch_taken=decision_branch,
        skill_evidence=skill_res.items,
        experience_evidence=exp_res.items,
        requirement_evidence=req_res.items,
        identified_strengths=strengths,
        identified_gaps=limited_gaps,
        unclear_or_missing_items=missing_info,
        follow_up_questions=follow_ups,
        ai_summary=ai_summary,
        workflow_trace=trace,
        responsible_ai_audit=audit,
        parse_warnings=resume.parse_warnings,
    )
