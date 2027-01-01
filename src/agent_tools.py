"""Explicit Agent Tools matching Section 3 & Section 4 of the assignment.

Implements the three parallel evaluation modules:
1. Skill Matching (`evaluate_skills`)
2. Experience Analysis (`analyze_experience`)
3. Requirement Evaluation (`evaluate_requirements`)

Plus reusable evidence extraction and missing/unclear evidence flagging tools.
Every claim is grounded in verbatim snippets from the parsed resume text.
"""

from __future__ import annotations

import re
import time
from typing import List, Set, Tuple

from src.jd_analyzer import SKILL_SYNONYMS
from src.schemas import (
    AnalyzedJobDescription,
    EvidenceItem,
    EvidenceStatus,
    ModuleResult,
    ParsedResume,
    RequirementPriority,
)


def _find_keyword_matches(text: str, keywords: List[str]) -> Tuple[int, List[str]]:
    """Return total mention count and deduplicated verbatim snippet quotes."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    total_mentions = 0
    quotes: List[str] = []
    seen_quotes: Set[str] = set()

    for line in lines:
        line_low = line.lower()
        line_hit = False
        for kw in keywords:
            kw_low = kw.lower().strip()
            if not kw_low:
                continue
            pattern = rf"(?<![a-z0-9]){re.escape(kw_low)}(?![a-z0-9])"
            hits = re.findall(pattern, line_low)
            if hits:
                total_mentions += len(hits)
                line_hit = True
        if line_hit:
            snippet = line if len(line) <= 180 else line[:177].rstrip() + "..."
            if snippet.lower() not in seen_quotes and len(quotes) < 3:
                seen_quotes.add(snippet.lower())
                quotes.append(snippet)

    return total_mentions, quotes


def _detect_sections_containing(resume: ParsedResume, keywords: List[str]) -> List[str]:
    found: List[str] = []
    section_dict = resume.sections.model_dump()
    for name, body in section_dict.items():
        if not body:
            continue
        cnt, _ = _find_keyword_matches(body, keywords)
        if cnt > 0:
            found.append(name)
    return found


def extract_skill_evidence(
    resume: ParsedResume,
    skill_name: str,
    priority: RequirementPriority,
) -> EvidenceItem:
    """Agent tool: locate verifiable resume evidence for a single technical skill."""
    keywords = SKILL_SYNONYMS.get(skill_name, [skill_name.lower()])
    # Ensure canonical skill name itself is always searched
    if skill_name.lower() not in [k.lower() for k in keywords]:
        keywords = [skill_name.lower()] + list(keywords)

    total_mentions, quotes = _find_keyword_matches(resume.redacted_text, keywords)
    sections = _detect_sections_containing(resume, keywords)
    in_applied_section = any(s in {"experience", "projects"} for s in sections)

    if total_mentions == 0:
        return EvidenceItem(
            criterion=skill_name,
            category="technical_skill",
            priority=priority,
            status=EvidenceStatus.NOT_EVIDENCED,
            score_0_to_100=0.0,
            mention_count=0,
            found_in_sections=[],
            evidence_quotes=[],
            explanation=(
                f"{skill_name} is not mentioned in the submitted resume. "
                "This indicates insufficient information—not proof the candidate lacks the skill."
            ),
            is_missing_information=True,
        )

    if (total_mentions >= 3 and in_applied_section) or (
        "experience" in sections and "projects" in sections
    ):
        status = EvidenceStatus.STRONG_EVIDENCE
        score = 95.0
        explanation = (
            f"Strong evidence found ({total_mentions} references across "
            f"{', '.join(sections) or 'resume'})."
        )
    elif in_applied_section or total_mentions >= 2:
        status = EvidenceStatus.EVIDENCE_FOUND
        score = 80.0
        explanation = (
            f"Relevant evidence found ({total_mentions} references in "
            f"{', '.join(sections) or 'resume'})."
        )
    else:
        status = EvidenceStatus.LIMITED_EVIDENCE
        score = 45.0
        explanation = (
            f"Limited evidence: mentioned only briefly ({total_mentions} reference) "
            f"in {', '.join(sections) or 'resume'} without clear implementation detail."
        )

    return EvidenceItem(
        criterion=skill_name,
        category="technical_skill",
        priority=priority,
        status=status,
        score_0_to_100=score,
        mention_count=total_mentions,
        found_in_sections=sections,
        evidence_quotes=quotes,
        explanation=explanation,
        is_missing_information=(status == EvidenceStatus.LIMITED_EVIDENCE),
    )


def evaluate_skills_module(
    resume: ParsedResume,
    jd: AnalyzedJobDescription,
) -> ModuleResult:
    """Parallel Module 1: Skill Matching."""
    t0 = time.perf_counter()
    items: List[EvidenceItem] = []

    for skill in jd.essential_skills:
        items.append(extract_skill_evidence(resume, skill, RequirementPriority.ESSENTIAL))
    for skill in jd.desirable_skills:
        items.append(extract_skill_evidence(resume, skill, RequirementPriority.DESIRABLE))

    if not items:
        return ModuleResult(
            module_name="Skill Matching",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            raw_score=50.0,
            items=[],
            notes=["No explicit technical skills were detected in the job description."],
        )

    # Weight essential skills 1.0 and desirable skills 0.4
    weighted_sum = 0.0
    total_w = 0.0
    for item in items:
        w = 1.0 if item.priority == RequirementPriority.ESSENTIAL else 0.4
        weighted_sum += item.score_0_to_100 * w
        total_w += w

    raw_score = round(weighted_sum / total_w, 1) if total_w > 0 else 0.0
    duration_ms = (time.perf_counter() - t0) * 1000.0
    notes = [
        f"Evaluated {len(jd.essential_skills)} essential and {len(jd.desirable_skills)} desirable skills."
    ]
    return ModuleResult(
        module_name="Skill Matching",
        duration_ms=duration_ms,
        raw_score=raw_score,
        items=items,
        notes=notes,
    )


def _action_keyword_overlap(source_text: str, target_text: str) -> Tuple[float, List[str]]:
    stop = {
        "the", "and", "for", "with", "that", "from", "into", "using", "across",
        "ensure", "have", "will", "able", "team", "work", "experience", "skills",
        "strong", "good", "years", "including", "such", "about", "their", "this",
    }
    target_tokens = {
        w for w in re.findall(r"[a-z][a-z0-9+#.\-]{2,}", target_text.lower()) if w not in stop
    }
    if not target_tokens:
        return 0.0, []
    src_tokens = {
        w for w in re.findall(r"[a-z][a-z0-9+#.\-]{2,}", source_text.lower()) if w not in stop
    }
    overlap = sorted(target_tokens & src_tokens)
    return len(overlap) / len(target_tokens), overlap


def analyze_experience_module(
    resume: ParsedResume,
    jd: AnalyzedJobDescription,
) -> ModuleResult:
    """Parallel Module 2: Experience Analysis (relevant duration & project evidence)."""
    t0 = time.perf_counter()
    items: List[EvidenceItem] = []

    stated = resume.stated_years_experience
    required = jd.required_years_experience

    # 1. Experience duration check
    if stated is None:
        exp_item = EvidenceItem(
            criterion="Relevant Experience Duration",
            category="experience",
            priority=RequirementPriority.ESSENTIAL,
            status=EvidenceStatus.NOT_EVIDENCED,
            score_0_to_100=35.0,  # Neutral partial credit; unclear rather than zero
            mention_count=0,
            found_in_sections=[],
            evidence_quotes=[],
            explanation=(
                "Years of experience could not be reliably extracted from the resume. "
                "Flagged as insufficient information for recruiter verification."
            ),
            is_missing_information=True,
        )
    elif required is None:
        score = min(100.0, 65.0 + stated * 6.0)
        exp_item = EvidenceItem(
            criterion="Relevant Experience Duration",
            category="experience",
            priority=RequirementPriority.ESSENTIAL,
            status=EvidenceStatus.EVIDENCE_FOUND if stated >= 2 else EvidenceStatus.LIMITED_EVIDENCE,
            score_0_to_100=round(score, 1),
            mention_count=1,
            found_in_sections=["experience"] if resume.sections.experience else ["summary"],
            evidence_quotes=[f"Stated / inferred experience: {stated:g} years"],
            explanation=(
                f"{stated:g} years stated or inferred from resume timeline "
                "(JD did not specify a minimum duration)."
            ),
            is_missing_information=False,
        )
    else:
        ratio = stated / max(required, 0.5)
        if ratio >= 1.15:
            status = EvidenceStatus.STRONG_EVIDENCE
            score = 95.0
        elif ratio >= 0.9:
            status = EvidenceStatus.EVIDENCE_FOUND
            score = 85.0
        elif ratio >= 0.6:
            status = EvidenceStatus.LIMITED_EVIDENCE
            score = 62.0
        else:
            status = EvidenceStatus.LIMITED_EVIDENCE
            score = max(30.0, round(ratio * 80.0, 1))
        exp_item = EvidenceItem(
            criterion="Relevant Experience Duration",
            category="experience",
            priority=RequirementPriority.ESSENTIAL,
            status=status,
            score_0_to_100=score,
            mention_count=1,
            found_in_sections=["experience"] if resume.sections.experience else ["summary"],
            evidence_quotes=[
                f"Stated / inferred experience: {stated:g} years (JD references {required:g}+ years)"
            ],
            explanation=(
                f"{stated:g} years evidenced against {required:g}+ years referenced in the JD."
            ),
            is_missing_information=(ratio < 0.75),
        )
    items.append(exp_item)

    # 2. Project & hands-on implementation evidence
    proj_text = resume.sections.projects
    exp_text = resume.sections.experience
    combined_work = f"{proj_text}\n{exp_text}".strip() or resume.redacted_text
    action_verbs = [
        "built", "designed", "implemented", "deployed", "automated",
        "migrated", "developed", "architected", "reduced", "improved",
        "configured", "optimized", "led", "maintained", "scaled",
    ]
    verb_count, verb_quotes = _find_keyword_matches(
        proj_text or combined_work, action_verbs
    )
    all_jd_skills = jd.essential_skills + jd.desirable_skills
    skills_in_projects = 0
    for sk in all_jd_skills:
        cnt, _ = _find_keyword_matches(
            proj_text or exp_text, SKILL_SYNONYMS.get(sk, [sk.lower()])
        )
        if cnt > 0:
            skills_in_projects += 1

    proj_skill_ratio = (
        skills_in_projects / len(all_jd_skills) if all_jd_skills else (0.7 if verb_count >= 2 else 0.3)
    )
    has_dedicated_projects = len(proj_text.strip()) >= 60

    if not has_dedicated_projects and verb_count < 2:
        proj_status = EvidenceStatus.NOT_EVIDENCED
        proj_score = 30.0
        proj_exp = (
            "No dedicated project implementation section or concrete delivery bullets detected. "
            "Marked as insufficient information for recruiter review."
        )
        proj_missing = True
    elif (has_dedicated_projects and proj_skill_ratio >= 0.45) or (verb_count >= 4 and proj_skill_ratio >= 0.55):
        proj_status = EvidenceStatus.STRONG_EVIDENCE
        proj_score = min(98.0, round(65.0 + proj_skill_ratio * 35.0, 1))
        proj_exp = (
            f"Strong implementation evidence ({skills_in_projects}/{max(len(all_jd_skills), 1)} "
            f"target skills evidenced in projects/experience, {verb_count} delivery action mentions)."
        )
        proj_missing = False
    elif verb_count >= 2 and proj_skill_ratio >= 0.25:
        proj_status = EvidenceStatus.EVIDENCE_FOUND
        proj_score = round(55.0 + proj_skill_ratio * 35.0, 1)
        proj_exp = (
            f"Project/delivery evidence found ({skills_in_projects}/{max(len(all_jd_skills), 1)} "
            "target skills referenced in hands-on context)."
        )
        proj_missing = False
    else:
        proj_status = EvidenceStatus.LIMITED_EVIDENCE
        proj_score = 45.0
        proj_exp = (
            "Limited project implementation detail matching the target role requirements."
        )
        proj_missing = True

    items.append(
        EvidenceItem(
            criterion="Project & Implementation Evidence",
            category="project",
            priority=RequirementPriority.ESSENTIAL,
            status=proj_status,
            score_0_to_100=proj_score,
            mention_count=verb_count,
            found_in_sections=[s for s in ("projects", "experience") if getattr(resume.sections, s)],
            evidence_quotes=verb_quotes,
            explanation=proj_exp,
            is_missing_information=proj_missing,
        )
    )

    raw_score = round((exp_item.score_0_to_100 * 0.6 + proj_score * 0.4), 1)
    duration_ms = (time.perf_counter() - t0) * 1000.0
    notes = [
        f"Experience duration score: {exp_item.score_0_to_100:.1f}/100 | "
        f"Project evidence score: {proj_score:.1f}/100"
    ]
    return ModuleResult(
        module_name="Experience Analysis",
        duration_ms=duration_ms,
        raw_score=raw_score,
        items=items,
        notes=notes,
    )


def evaluate_requirements_module(
    resume: ParsedResume,
    jd: AnalyzedJobDescription,
) -> ModuleResult:
    """Parallel Module 3: Requirement Evaluation (role alignment, responsibilities, certifications)."""
    t0 = time.perf_counter()
    items: List[EvidenceItem] = []

    # 1. Role / Responsibility Alignment
    if jd.responsibilities:
        total_ratio = 0.0
        for resp in jd.responsibilities[:6]:
            ratio, overlap = _action_keyword_overlap(resume.redacted_text, resp)
            total_ratio += ratio
            _, quotes = _find_keyword_matches(resume.redacted_text, overlap[:4]) if overlap else (0, [])
            if ratio >= 0.45:
                st = EvidenceStatus.STRONG_EVIDENCE
                sc = min(96.0, 65.0 + ratio * 35.0)
                miss = False
            elif ratio >= 0.25:
                st = EvidenceStatus.EVIDENCE_FOUND
                sc = 55.0 + ratio * 45.0
                miss = False
            elif ratio >= 0.1:
                st = EvidenceStatus.LIMITED_EVIDENCE
                sc = 40.0
                miss = True
            else:
                st = EvidenceStatus.NOT_EVIDENCED
                sc = 15.0
                miss = True
            items.append(
                EvidenceItem(
                    criterion=f"Duty: {resp[:85]}",
                    category="responsibility",
                    priority=RequirementPriority.ESSENTIAL,
                    status=st,
                    score_0_to_100=round(sc, 1),
                    mention_count=len(overlap),
                    found_in_sections=_detect_sections_containing(resume, overlap[:4]) if overlap else [],
                    evidence_quotes=quotes,
                    explanation=(
                        f"Matched terms: {', '.join(overlap[:6])}."
                        if overlap
                        else "No clear resume evidence mapped to this responsibility (insufficient information)."
                    ),
                    is_missing_information=miss,
                )
            )
    else:
        ratio, overlap = _action_keyword_overlap(resume.redacted_text, jd.raw_text)
        sc = round(min(92.0, 35.0 + ratio * 90.0), 1)
        items.append(
            EvidenceItem(
                criterion="Overall Role Alignment",
                category="responsibility",
                priority=RequirementPriority.ESSENTIAL,
                status=EvidenceStatus.EVIDENCE_FOUND if sc >= 65 else EvidenceStatus.LIMITED_EVIDENCE,
                score_0_to_100=sc,
                mention_count=len(overlap),
                found_in_sections=["experience"] if resume.sections.experience else ["other"],
                evidence_quotes=[],
                explanation=f"Keyword overlap across job description: {', '.join(overlap[:8]) or 'limited'}.",
                is_missing_information=(sc < 55),
            )
        )

    # 2. Relevant Certifications
    cert_matches = resume.extracted_certifications
    if jd.certifications:
        for req_cert in jd.certifications:
            cnt, quotes = _find_keyword_matches(
                resume.sections.certifications + "\n" + resume.redacted_text,
                [req_cert],
            )
            if cnt > 0:
                items.append(
                    EvidenceItem(
                        criterion=f"Certification: {req_cert}",
                        category="certification",
                        priority=RequirementPriority.DESIRABLE,
                        status=EvidenceStatus.EVIDENCE_FOUND,
                        score_0_to_100=95.0,
                        mention_count=cnt,
                        found_in_sections=["certifications"] if resume.sections.certifications else ["other"],
                        evidence_quotes=quotes,
                        explanation=f"Certification '{req_cert}' evidenced in resume.",
                        is_missing_information=False,
                    )
                )
            else:
                items.append(
                    EvidenceItem(
                        criterion=f"Certification: {req_cert}",
                        category="certification",
                        priority=RequirementPriority.DESIRABLE,
                        status=EvidenceStatus.NOT_EVIDENCED,
                        score_0_to_100=20.0,
                        mention_count=0,
                        found_in_sections=[],
                        evidence_quotes=[],
                        explanation=(
                            f"'{req_cert}' not listed in resume (marked as Not evidenced / "
                            "Insufficient information)."
                        ),
                        is_missing_information=True,
                    )
                )
    else:
        cert_score = min(100.0, 50.0 + len(cert_matches) * 25.0) if cert_matches else 40.0
        items.append(
            EvidenceItem(
                criterion="Relevant Certifications",
                category="certification",
                priority=RequirementPriority.DESIRABLE,
                status=EvidenceStatus.EVIDENCE_FOUND if cert_matches else EvidenceStatus.NOT_EVIDENCED,
                score_0_to_100=cert_score,
                mention_count=len(cert_matches),
                found_in_sections=["certifications"] if cert_matches else [],
                evidence_quotes=cert_matches[:3],
                explanation=(
                    f"Certifications detected: {', '.join(cert_matches[:4])}."
                    if cert_matches
                    else "No certifications listed in resume; JD does not mandate specific certifications."
                ),
                is_missing_information=not bool(cert_matches),
            )
        )

    role_items = [i for i in items if i.category == "responsibility"]
    cert_items = [i for i in items if i.category == "certification"]
    role_avg = sum(i.score_0_to_100 for i in role_items) / len(role_items) if role_items else 50.0
    cert_avg = sum(i.score_0_to_100 for i in cert_items) / len(cert_items) if cert_items else 50.0
    raw_score = round(role_avg * 0.75 + cert_avg * 0.25, 1)

    return ModuleResult(
        module_name="Requirement Evaluation",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        raw_score=raw_score,
        items=items,
        notes=[
            f"Role alignment score: {role_avg:.1f}/100 | Certifications score: {cert_avg:.1f}/100"
        ],
    )


def flag_missing_or_unclear_evidence(
    all_items: List[EvidenceItem],
) -> Tuple[List[str], List[str]]:
    """Agent tool for the 'No / Unclear' branch of the Evidence Sufficient? diamond."""
    limited_gaps: List[str] = []
    missing_info: List[str] = []
    for item in all_items:
        if item.status == EvidenceStatus.NOT_EVIDENCED:
            missing_info.append(
                f"{item.criterion} ({item.priority.value}): Not evidenced / Insufficient information"
            )
        elif item.status == EvidenceStatus.LIMITED_EVIDENCE:
            limited_gaps.append(
                f"{item.criterion} ({item.priority.value}): Limited evidence ({item.explanation})"
            )
    return limited_gaps, missing_info
