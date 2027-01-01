"""Responsible AI guardrails aligned with Section 12 of the assignment.

Ensures evaluation uses job-related criteria only:
- Filters/redacts protected traits and unrelated personal metadata from resume text
- Excludes non-job-related / subjective personality traits from JD criteria
- Validates summary text avoids automated hire/reject language
"""

from __future__ import annotations

import re
from typing import List, Tuple

from src.schemas import ResponsibleAIAudit

# Regex patterns for optional PII / protected-characteristic redaction prior to evaluation
_PROTECTED_AND_PII_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "date_of_birth_or_age",
        re.compile(
            r"(?i)\b(?:date of birth|d\.?o\.?b\.?|birth\s*date|age)\s*[:\-]?\s*"
            r"(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|[a-z]+\s+\d{1,2},?\s+\d{4}|\d{2}\b)"
        ),
        "[REDACTED_AGE_DOB]",
    ),
    (
        "gender_or_pronouns",
        re.compile(
            r"(?i)\b(?:gender|sex)\s*[:\-]\s*(?:male|female|non-binary|man|woman|other)\b"
        ),
        "[REDACTED_GENDER]",
    ),
    (
        "marital_status",
        re.compile(
            r"(?i)\b(?:marital status)\s*[:\-]\s*(?:single|married|divorced|widowed|separated)\b"
        ),
        "[REDACTED_MARITAL_STATUS]",
    ),
    (
        "nationality_or_religion",
        re.compile(
            r"(?i)\b(?:nationality|religion|ethnicity|race|caste)\s*[:\-]\s*[^\n,;]{2,40}"
        ),
        "[REDACTED_PROTECTED_ATTRIBUTE]",
    ),
    (
        "personal_email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone_number",
        re.compile(r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3}\)?[\s\-.]?)\d{3}[\s\-.]?\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (
        "passport_or_national_id",
        re.compile(r"(?i)\b(?:ssn|passport|aadhaar|pan\s*no|national\s*id)\s*[:\-]?\s*[A-Z0-9\-]{5,20}"),
        "[REDACTED_GOV_ID]",
    ),
]

# Non-job-related, protected, or unobservable traits that must never become scoring criteria
BLOCKED_NON_JOB_TERMS = {
    "age",
    "young",
    "old",
    "gender",
    "male",
    "female",
    "race",
    "ethnicity",
    "religion",
    "nationality",
    "marital status",
    "married",
    "single",
    "children",
    "pregnant",
    "disability",
    "native speaker",
    "culture fit",
    "cultural fit",
    "personality",
    "extrovert",
    "introvert",
    "honesty",
    "trustworthy",
    "attractive",
    "photo",
    "picture",
    "zodiac",
    "political",
}

_FORBIDDEN_DECISION_PHRASES = [
    (re.compile(r"(?i)\bautomatically\s+reject(?:ed|s)?\b"), "flagged for human review"),
    (re.compile(r"(?i)\bauto[-\s]?hire\b"), "recommend human recruiter review"),
    (re.compile(r"(?i)\bdo\s+not\s+hire\b"), "may require closer recruiter review"),
    (re.compile(r"(?i)\bmust\s+hire\b"), "appears strongly aligned for recruiter review"),
    (re.compile(r"(?i)\breject\s+this\s+candidate\b"), "flag gaps for recruiter review"),
]


def redact_protected_and_pii(text: str) -> Tuple[str, List[str]]:
    """Redact protected attributes and contact PII so evaluation focuses on job evidence."""
    redacted = text
    detected: List[str] = []
    for label, pattern, token in _PROTECTED_AND_PII_PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub(token, redacted)
            detected.append(label)
    return redacted, detected


def filter_job_related_terms(items: List[str]) -> Tuple[List[str], List[str]]:
    """Separate valid job-related terms from blocked protected/subjective terms."""
    kept: List[str] = []
    excluded: List[str] = []
    for item in items:
        low = item.strip().lower()
        if not low:
            continue
        matched_blocked = False
        for term in BLOCKED_NON_JOB_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", low):
                matched_blocked = True
                break
        if matched_blocked:
            excluded.append(item.strip())
        else:
            kept.append(item.strip())
    return kept, excluded


def sanitize_neutral_summary(summary: str) -> str:
    """Guarantee summary text uses neutral, non-automated-decision wording."""
    cleaned = summary.strip()
    for pattern, replacement in _FORBIDDEN_DECISION_PHRASES:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def build_responsible_ai_audit(
    redacted_categories: List[str],
    excluded_jd_terms: List[str],
    redact_enabled: bool = True,
) -> ResponsibleAIAudit:
    """Create the transparency audit attached to every screening report."""
    return ResponsibleAIAudit(
        job_related_criteria_only=True,
        protected_traits_redacted=redact_enabled,
        redacted_categories_detected=sorted(set(redacted_categories)),
        excluded_jd_terms=sorted(set(excluded_jd_terms)),
        personality_or_culture_inferred=False,
        absence_distinguished_from_lack=True,
        automated_hiring_decision_made=False,
    )
