"""Pydantic data models for the AI-Powered Resume Screening Agent pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class EvidenceStatus(str, Enum):
    """Explicitly distinguishes levels of evidence from absence of evidence."""

    STRONG_EVIDENCE = "Strong evidence found"
    EVIDENCE_FOUND = "Evidence found"
    LIMITED_EVIDENCE = "Limited evidence"
    NOT_EVIDENCED = "Not evidenced / Insufficient information"


class RequirementPriority(str, Enum):
    ESSENTIAL = "essential"
    DESIRABLE = "desirable"


class ScoringWeights(BaseModel):
    """Configurable weights mirroring Section 7 of the assignment specification."""

    technical_skills: float = Field(default=40.0, ge=0.0, le=100.0)
    relevant_experience: float = Field(default=25.0, ge=0.0, le=100.0)
    project_experience: float = Field(default=15.0, ge=0.0, le=100.0)
    role_alignment: float = Field(default=15.0, ge=0.0, le=100.0)
    relevant_certifications: float = Field(default=5.0, ge=0.0, le=100.0)

    def as_dict(self) -> Dict[str, float]:
        return {
            "technical_skills": self.technical_skills,
            "relevant_experience": self.relevant_experience,
            "project_experience": self.project_experience,
            "role_alignment": self.role_alignment,
            "relevant_certifications": self.relevant_certifications,
        }

    def normalized(self) -> Dict[str, float]:
        raw = self.as_dict()
        total = sum(raw.values())
        if total <= 0:
            raise ValueError("At least one scoring weight must be greater than zero.")
        return {k: (v / total) * 100.0 for k, v in raw.items()}


class ResumeSectionMap(BaseModel):
    summary: str = ""
    skills: str = ""
    experience: str = ""
    projects: str = ""
    education: str = ""
    certifications: str = ""
    other: str = ""


class ParsedResume(BaseModel):
    filename: str
    candidate_name: str
    raw_text: str
    redacted_text: str
    page_count: int = 1
    parser_used: str = "pymupdf"
    sections: ResumeSectionMap = Field(default_factory=ResumeSectionMap)
    stated_years_experience: Optional[float] = None
    extracted_certifications: List[str] = Field(default_factory=list)
    redacted_items: List[str] = Field(default_factory=list)
    parse_warnings: List[str] = Field(default_factory=list)


class JobRequirement(BaseModel):
    name: str
    category: str = Field(
        description="technical_skill | experience | responsibility | qualification | certification"
    )
    priority: RequirementPriority = RequirementPriority.ESSENTIAL
    keywords: List[str] = Field(default_factory=list)


class AnalyzedJobDescription(BaseModel):
    role_title: str = "Target Role"
    raw_text: str
    essential_skills: List[str] = Field(default_factory=list)
    desirable_skills: List[str] = Field(default_factory=list)
    required_years_experience: Optional[float] = None
    responsibilities: List[str] = Field(default_factory=list)
    qualifications: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    structured_requirements: List[JobRequirement] = Field(default_factory=list)
    excluded_non_job_terms: List[str] = Field(default_factory=list)
    analysis_mode: str = "local_evidence_engine"


class EvidenceItem(BaseModel):
    criterion: str
    category: str
    priority: RequirementPriority = RequirementPriority.ESSENTIAL
    status: EvidenceStatus
    score_0_to_100: float = Field(ge=0.0, le=100.0)
    mention_count: int = 0
    found_in_sections: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(default_factory=list)
    explanation: str = ""
    is_missing_information: bool = False


class ModuleResult(BaseModel):
    module_name: str
    duration_ms: float
    raw_score: float = Field(ge=0.0, le=100.0)
    items: List[EvidenceItem] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class WorkflowStep(BaseModel):
    step_id: str
    stage: str
    status: str  # completed | branched_yes | branched_no | flagged | reconverged
    detail: str
    duration_ms: float = 0.0


class CriterionScore(BaseModel):
    criterion_key: str
    criterion_label: str
    configured_weight_pct: float
    normalized_weight_pct: float
    raw_score: float
    weighted_contribution: float
    rationale: str


class ScoreBreakdown(BaseModel):
    total_score: float = Field(ge=0.0, le=100.0)
    formula_explanation: str
    criteria: List[CriterionScore] = Field(default_factory=list)


class RecruiterReviewState(BaseModel):
    decision: str = "Pending Human Review"
    notes: str = ""
    reviewer_name: str = ""
    reviewed_at: Optional[str] = None


class ResponsibleAIAudit(BaseModel):
    job_related_criteria_only: bool = True
    protected_traits_redacted: bool = True
    redacted_categories_detected: List[str] = Field(default_factory=list)
    excluded_jd_terms: List[str] = Field(default_factory=list)
    personality_or_culture_inferred: bool = False
    absence_distinguished_from_lack: bool = True
    automated_hiring_decision_made: bool = False
    disclaimer: str = (
        "This report summarizes verifiable evidence present in the submitted resume "
        "against job-related criteria only. Missing mentions are labeled as "
        "'Not evidenced / Insufficient information' rather than proof a candidate lacks "
        "the skill. A human recruiter remains solely responsible for all hiring decisions."
    )


class ScreeningReport(BaseModel):
    report_id: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    candidate_name: str
    filename: str
    role_title: str
    analysis_mode: str
    stated_years_experience: Optional[float] = None
    score_breakdown: ScoreBreakdown
    evidence_sufficient: bool
    decision_branch_taken: str
    skill_evidence: List[EvidenceItem] = Field(default_factory=list)
    experience_evidence: List[EvidenceItem] = Field(default_factory=list)
    requirement_evidence: List[EvidenceItem] = Field(default_factory=list)
    identified_strengths: List[str] = Field(default_factory=list)
    identified_gaps: List[str] = Field(default_factory=list)
    unclear_or_missing_items: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    ai_summary: str
    workflow_trace: List[WorkflowStep] = Field(default_factory=list)
    responsible_ai_audit: ResponsibleAIAudit = Field(
        default_factory=ResponsibleAIAudit
    )
    recruiter_review: RecruiterReviewState = Field(
        default_factory=RecruiterReviewState
    )
    parse_warnings: List[str] = Field(default_factory=list)
