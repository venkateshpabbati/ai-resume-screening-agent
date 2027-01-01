"""Independent Resume Parser module (PyMuPDF primary, pdfplumber fallback).

Accepts PDF bytes or file paths, extracts text, segments sections, identifies stated
experience duration and certifications, and applies Responsible AI PII/trait redaction.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from src.responsible_ai import redact_protected_and_pii
from src.schemas import ParsedResume, ResumeSectionMap

_SECTION_HEADERS: Dict[str, List[str]] = {
    "summary": [
        "summary",
        "professional summary",
        "profile",
        "objective",
        "about",
        "about me",
        "executive summary",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "tools & technologies",
        "tools and technologies",
        "key skills",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "career history",
        "work history",
    ],
    "projects": [
        "projects",
        "key projects",
        "selected projects",
        "project experience",
        "technical projects",
        "notable projects",
    ],
    "education": [
        "education",
        "academic background",
        "academics",
        "qualifications",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "licenses and certifications",
        "credentials",
        "training & certifications",
    ],
}

_KNOWN_CERT_PATTERNS = [
    r"AWS\s+Certified\s+[A-Za-z0-9\s\-–]+",
    r"CKA\b",
    r"CKAD\b",
    r"CKS\b",
    r"Certified\s+Kubernetes\s+[A-Za-z\s]+",
    r"HashiCorp\s+Certified[:\s\-]+[A-Za-z0-9\s]+",
    r"Terraform\s+Associate",
    r"Google\s+Cloud\s+Certified[:\s\-]+[A-Za-z0-9\s]+",
    r"Professional\s+Cloud\s+Architect",
    r"Microsoft\s+Certified[:\s\-]+[A-Za-z0-9\s]+",
    r"AZ-\d{3}",
    r"DP-\d{3}",
    r"AI-\d{3}",
    r"CompTIA\s+[A-Za-z0-9+]+",
    r"CISSP\b",
    r"PMP\b",
    r"Scrum\s+Master",
    r"CSM\b",
    r"RHCE\b",
    r"RHCSA\b",
    r"TensorFlow\s+Developer\s+Certificate",
    r"DeepLearning\.AI",
    r"Databricks\s+Certified\s+[A-Za-z\s]+",
    r"Oracle\s+Certified\s+[A-Za-z\s]+",
    r"Docker\s+Certified\s+Associate",
]


def _extract_with_pymupdf(pdf_bytes: bytes) -> Tuple[str, int]:
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages: List[str] = []
        for page in doc:
            pages.append(page.get_text("text"))
        return "\n".join(pages).strip(), len(doc)
    finally:
        doc.close()


def _extract_with_pdfplumber(pdf_bytes: bytes) -> Tuple[str, int]:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        pages = [(page.extract_text() or "") for page in pdf.pages]
        return "\n".join(pages).strip(), len(pdf.pages)


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _match_section_header(line: str) -> Optional[str]:
    normalized = re.sub(r"[:\-–—|•\s]+$", "", line.strip().lower())
    normalized = re.sub(r"^[•\-\*\d\.\s]+", "", normalized)
    if not normalized or len(normalized) > 40:
        return None
    for section_key, aliases in _SECTION_HEADERS.items():
        if normalized in aliases:
            return section_key
    return None


def split_into_sections(text: str) -> ResumeSectionMap:
    """Split resume text into logical sections using header heuristics."""
    buckets: Dict[str, List[str]] = {
        "summary": [],
        "skills": [],
        "experience": [],
        "projects": [],
        "education": [],
        "certifications": [],
        "other": [],
    }
    current = "other"
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        header = _match_section_header(stripped)
        if header:
            current = header
            continue
        buckets[current].append(stripped)
    return ResumeSectionMap(**{k: "\n".join(v) for k, v in buckets.items()})


def _infer_candidate_name(text: str, filename: str) -> str:
    """Infer candidate display name from the top lines or fall back to filename."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    for line in lines[:5]:
        # Skip lines that look like contact info, headers, or URLs
        if "@" in line or "http" in line.lower() or "linkedin" in line.lower():
            continue
        if re.search(r"\d{3,}", line):
            continue
        if _match_section_header(line):
            continue
        if 2 <= len(line.split()) <= 4 and re.match(r"^[A-Za-z][A-Za-z\.\'\-\s]+$", line):
            return line.title() if line.isupper() else line

    stem = Path(filename).stem
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\b(resume|cv|final|updated|\d{4})\b", "", stem, flags=re.I).strip()
    return stem.title() if stem else Path(filename).stem


def extract_years_experience(text: str) -> Optional[float]:
    """Extract explicitly stated years of experience or estimate from work history dates."""
    explicit_matches = re.findall(
        r"(?i)\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years|yrs)(?:\s+of)?\s+(?:experience|exp)\b",
        text,
    )
    if not explicit_matches:
        explicit_matches = re.findall(
            r"(?i)(?:experience|over|with)\s*[:\-]?\s*(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years|yrs)\b",
            text,
        )
    if explicit_matches:
        values = [float(m) for m in explicit_matches if 0 < float(m) <= 45]
        if values:
            return round(max(values), 1)

    # Fallback: estimate span from YYYY - YYYY/Present ranges in experience section
    current_year = datetime.now().year
    ranges = re.findall(
        r"\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(20\d{2}|present|current|now)\b",
        text,
        flags=re.I,
    )
    intervals: List[Tuple[int, int]] = []
    for start_s, end_s in ranges:
        start_y = int(start_s)
        end_y = current_year if end_s.lower() in {"present", "current", "now"} else int(end_s)
        if 1990 <= start_y <= end_y <= current_year + 1 and (end_y - start_y) <= 40:
            intervals.append((start_y, end_y))

    if intervals:
        # Merge overlapping intervals to avoid double-counting parallel roles
        intervals.sort()
        merged: List[Tuple[int, int]] = [intervals[0]]
        for s, e in intervals[1:]:
            ps, pe = merged[-1]
            if s <= pe:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        total_years = sum(e - s for s, e in merged)
        if total_years > 0:
            return float(round(total_years, 1))
    return None


def extract_certifications(text: str, cert_section: str) -> List[str]:
    """Extract certification names from the dedicated section and known patterns."""
    found: List[str] = []
    seen_lower = set()

    def _add(item: str) -> None:
        cleaned = re.sub(r"^[\-\*•\s]+", "", item).strip(" ,.;|")
        cleaned = re.sub(r"\s*\(?\b20\d{2}\b\)?\s*$", "", cleaned).strip()
        if 2 <= len(cleaned) <= 90 and cleaned.lower() not in seen_lower:
            seen_lower.add(cleaned.lower())
            found.append(cleaned)

    if cert_section:
        for line in cert_section.split("\n"):
            line_clean = re.sub(r"^[\-\*•\s]+", "", line).strip()
            if len(line_clean) >= 3:
                _add(line_clean)

    for pattern in _KNOWN_CERT_PATTERNS:
        for match in re.findall(pattern, text, flags=re.I):
            _add(match)

    return found


def parse_resume_pdf(
    source: Union[str, Path, bytes],
    filename: Optional[str] = None,
    redact_pii: bool = True,
) -> ParsedResume:
    """Parse a single PDF resume into a structured ParsedResume object."""
    warnings: List[str] = []
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        pdf_bytes = path.read_bytes()
    else:
        filename = filename or "uploaded_resume.pdf"
        pdf_bytes = source

    raw_text = ""
    page_count = 0
    parser_used = "pymupdf"

    try:
        raw_text, page_count = _extract_with_pymupdf(pdf_bytes)
    except Exception as exc:
        warnings.append(f"PyMuPDF extraction failed ({exc}); tried pdfplumber fallback.")
        parser_used = "pdfplumber"

    if len(raw_text.strip()) < 40:
        try:
            fallback_text, fallback_pages = _extract_with_pdfplumber(pdf_bytes)
            if len(fallback_text.strip()) > len(raw_text.strip()):
                raw_text = fallback_text
                page_count = fallback_pages
                parser_used = "pdfplumber"
        except Exception as exc:
            warnings.append(f"pdfplumber fallback failed: {exc}")

    cleaned_raw = _clean_text(raw_text)
    if len(cleaned_raw) < 40:
        warnings.append(
            "Very little text extracted from PDF (it may be scanned or image-based)."
        )

    candidate_name = _infer_candidate_name(cleaned_raw, filename)

    redacted_items: List[str] = []
    eval_text = cleaned_raw
    if redact_pii:
        eval_text, redacted_items = redact_protected_and_pii(cleaned_raw)

    sections = split_into_sections(eval_text)
    exp_text = sections.experience or eval_text
    stated_years = extract_years_experience(sections.summary + "\n" + exp_text)
    if stated_years is None:
        stated_years = extract_years_experience(eval_text)

    certs = extract_certifications(eval_text, sections.certifications)

    return ParsedResume(
        filename=filename,
        candidate_name=candidate_name,
        raw_text=cleaned_raw,
        redacted_text=eval_text,
        page_count=max(page_count, 1),
        parser_used=parser_used,
        sections=sections,
        stated_years_experience=stated_years,
        extracted_certifications=certs,
        redacted_items=redacted_items,
        parse_warnings=warnings,
    )
