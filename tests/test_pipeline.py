"""End-to-end pytest suite for the AI-Powered Resume Screening Agent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.jd_analyzer import analyze_job_description
from src.report_generator import (
    build_comparison_dataframe,
    report_to_json,
    report_to_markdown,
)
from src.responsible_ai import filter_job_related_terms, redact_protected_and_pii, sanitize_neutral_summary
from src.resume_parser import parse_resume_pdf
from src.schemas import EvidenceStatus, ScoringWeights
from src.screening_agent import screen_candidate

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_RESUMES = ROOT / "samples" / "resumes"
SAMPLES_JDS = ROOT / "samples" / "job_descriptions"


def test_pii_and_protected_trait_redaction():
    raw = (
        "Jane Smith\n"
        "Email: jane@example.com | Phone: +1 555-123-4567\n"
        "Age: 31 | Gender: Female | Marital Status: Married\n"
        "Nationality: Indian\n"
        "Skills: AWS, Kubernetes, Terraform"
    )
    redacted, cats = redact_protected_and_pii(raw)
    assert "jane@example.com" not in redacted
    assert "555-123-4567" not in redacted
    assert "Female" not in redacted
    assert "Married" not in redacted
    assert "AWS, Kubernetes, Terraform" in redacted
    assert "date_of_birth_or_age" in cats
    assert "gender_or_pronouns" in cats
    assert "personal_email" in cats


def test_filter_non_job_terms_and_neutral_summary():
    kept, excluded = filter_job_related_terms(
        ["AWS", "Terraform", "strong cultural fit", "young and energetic", "Kubernetes"]
    )
    assert "AWS" in kept
    assert "Terraform" in kept
    assert len(excluded) == 2

    sanitized = sanitize_neutral_summary(
        "We should automatically reject this candidate based on missing Terraform."
    )
    assert "automatically reject" not in sanitized.lower()


def test_parse_sample_pdfs():
    john = parse_resume_pdf(SAMPLES_RESUMES / "john_doe_devops.pdf", redact_pii=True)
    assert john.candidate_name == "John Doe"
    assert john.stated_years_experience == 4.0
    assert john.page_count >= 1
    assert "AWS" in john.redacted_text
    assert "personal_email" in john.redacted_items

    jane = parse_resume_pdf(SAMPLES_RESUMES / "jane_smith_devops.pdf", redact_pii=True)
    assert jane.candidate_name == "Jane Smith"
    assert "gender_or_pronouns" in jane.redacted_items
    assert "date_of_birth_or_age" in jane.redacted_items
    assert any("Terraform" in c for c in jane.extracted_certifications)


def test_jd_analyzer_devops():
    jd_text = (SAMPLES_JDS / "devops_engineer_jd.txt").read_text(encoding="utf-8")
    jd = analyze_job_description(jd_text)
    assert "DevOps" in jd.role_title
    assert jd.required_years_experience == 3.0
    for expected in ["AWS", "Kubernetes", "Docker", "Terraform", "Jenkins"]:
        assert expected in jd.essential_skills
    assert len(jd.responsibilities) >= 3


def test_end_to_end_devops_comparison_and_branching():
    jd_text = (SAMPLES_JDS / "devops_engineer_jd.txt").read_text(encoding="utf-8")
    jd = analyze_job_description(jd_text)

    reports = []
    for fname in ["john_doe_devops.pdf", "jane_smith_devops.pdf", "alex_kumar_systems.pdf"]:
        parsed = parse_resume_pdf(SAMPLES_RESUMES / fname, redact_pii=True)
        reports.append(screen_candidate(parsed, jd))

    by_name = {r.candidate_name: r for r in reports}
    jane = by_name["Jane Smith"]
    john = by_name["John Doe"]
    alex = by_name["Alex Kumar"]

    # Ordering reflects real evidence in sample PDFs
    assert jane.score_breakdown.total_score > john.score_breakdown.total_score
    assert john.score_breakdown.total_score > alex.score_breakdown.total_score

    # Both decision branches are exercised properly
    assert jane.evidence_sufficient is True
    assert "Yes" in jane.decision_branch_taken
    assert alex.evidence_sufficient is False
    assert "No / Unclear" in alex.decision_branch_taken

    # Missing skill is labeled explicitly, never claimed as "lacks skill"
    alex_k8s = [i for i in alex.skill_evidence if i.criterion == "Kubernetes"][0]
    assert alex_k8s.status == EvidenceStatus.NOT_EVIDENCED
    assert "insufficient information" in alex_k8s.explanation.lower()

    # Responsible AI guarantees
    for r in reports:
        assert r.responsible_ai_audit.automated_hiring_decision_made is False
        assert r.responsible_ai_audit.absence_distinguished_from_lack is True
        assert r.responsible_ai_audit.personality_or_culture_inferred is False
        stages = [s.stage for s in r.workflow_trace]
        assert "Evidence Sufficient?" in stages
        assert "Reconverge & Calculate Weighted Score" in stages

    # Exports are valid JSON & Markdown & DataFrame
    parsed_json = json.loads(report_to_json(john))
    assert parsed_json["candidate_name"] == "John Doe"
    md = report_to_markdown(john)
    assert "Candidate Screening Report: John Doe" in md
    df = build_comparison_dataframe(reports)
    assert len(df) == 3
    assert df.iloc[0]["Candidate"] == "Jane Smith"


def test_configurable_weights_normalization():
    jd_text = (SAMPLES_JDS / "devops_engineer_jd.txt").read_text(encoding="utf-8")
    jd = analyze_job_description(jd_text)
    john = parse_resume_pdf(SAMPLES_RESUMES / "john_doe_devops.pdf")

    weights = ScoringWeights(
        technical_skills=80,
        relevant_experience=0,
        project_experience=0,
        role_alignment=0,
        relevant_certifications=20,
    )
    report = screen_candidate(john, jd, weights=weights)
    norm_sum = sum(c.normalized_weight_pct for c in report.score_breakdown.criteria)
    assert abs(norm_sum - 100.0) < 0.05

    # Zero weights must fail cleanly
    with pytest.raises(ValueError):
        ScoringWeights(
            technical_skills=0,
            relevant_experience=0,
            project_experience=0,
            role_alignment=0,
            relevant_certifications=0,
        ).normalized()


def test_end_to_end_aiml_screening():
    jd_text = (SAMPLES_JDS / "ai_ml_engineer_jd.txt").read_text(encoding="utf-8")
    jd = analyze_job_description(jd_text)
    priya = parse_resume_pdf(SAMPLES_RESUMES / "priya_nair_aiml.pdf")
    rohan = parse_resume_pdf(SAMPLES_RESUMES / "rohan_mehta_data_analyst.pdf")

    r_priya = screen_candidate(priya, jd)
    r_rohan = screen_candidate(rohan, jd)
    assert r_priya.score_breakdown.total_score > r_rohan.score_breakdown.total_score
    assert r_priya.score_breakdown.total_score >= 70.0
    assert r_rohan.evidence_sufficient is False
