"""Optional Gemini API wrapper using the current google-genai Interactions API.

Uses structured JSON output (`response_format` with `type: "text"` and
`mime_type: "application/json"`) and `store=False` for candidate privacy.
Falls back cleanly to the deterministic local engine when no API key is configured.
"""

from __future__ import annotations

import os
from typing import List, Optional, Type, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")


class LLMJobDescriptionExtraction(BaseModel):
    role_title: str = Field(description="Job role title inferred from the JD.")
    essential_skills: List[str] = Field(
        default_factory=list,
        description="Must-have technical skills, tools, languages, or platforms.",
    )
    desirable_skills: List[str] = Field(
        default_factory=list,
        description="Nice-to-have or preferred technical skills and tools.",
    )
    required_years_experience: Optional[float] = Field(
        default=None,
        description="Minimum stated years of relevant experience, if specified.",
    )
    responsibilities: List[str] = Field(
        default_factory=list,
        description="Key day-to-day job duties and responsibilities.",
    )
    qualifications: List[str] = Field(
        default_factory=list,
        description="Job-related educational or professional qualifications.",
    )
    certifications: List[str] = Field(
        default_factory=list,
        description="Relevant certifications mentioned in the JD.",
    )


class LLMScreeningNarrative(BaseModel):
    ai_summary: str = Field(
        description=(
            "Objective 2-4 sentence summary based ONLY on resume evidence. "
            "Must distinguish missing info from lack of skill and must NOT "
            "recommend hiring or rejecting automatically."
        )
    )
    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="3-5 specific, job-related interview/screening questions for the recruiter.",
    )


class GeminiClientWrapper:
    """Thin wrapper over google-genai Interactions API with safe fallback."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        self.model = (model or DEFAULT_GEMINI_MODEL).strip()
        self._client = None

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_structured(self, prompt: str, response_model: Type[T]) -> Optional[T]:
        """Call Gemini Interactions API and validate JSON output into a Pydantic model."""
        if not self.is_available:
            return None
        try:
            client = self._get_client()
            interaction = client.interactions.create(
                model=self.model,
                input=prompt,
                store=False,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": response_model.model_json_schema(),
                },
            )
            if not interaction.output_text:
                return None
            return response_model.model_validate_json(interaction.output_text)
        except Exception:
            return None

    def extract_jd(self, jd_text: str) -> Optional[LLMJobDescriptionExtraction]:
        prompt = (
            "You are a Job Description Analyzer for a Responsible AI hiring assistant. "
            "Extract ONLY objective, job-related requirements from the job description below. "
            "Exclude protected traits, personal characteristics, personality, honesty, or cultural fit.\n\n"
            f"JOB DESCRIPTION:\n{jd_text}"
        )
        return self.generate_structured(prompt, LLMJobDescriptionExtraction)

    def synthesize_narrative(
        self,
        role_title: str,
        candidate_name: str,
        score_total: float,
        strengths: List[str],
        gaps: List[str],
        missing_info: List[str],
        evidence_digest: str,
    ) -> Optional[LLMScreeningNarrative]:
        prompt = (
            "You are a neutral AI Resume Screening assistant preparing a report for a human recruiter.\n"
            "Rules:\n"
            "- Rely ONLY on the evidence provided below.\n"
            "- Never infer personality, honesty, cultural fit, or protected traits.\n"
            "- Distinguish 'Not evidenced / Insufficient information' from proven lack of a skill.\n"
            "- Never say hire, do not hire, or automatically reject. Frame outputs for human recruiter review.\n\n"
            f"Role: {role_title}\n"
            f"Candidate: {candidate_name}\n"
            f"Illustrative Weighted Score: {score_total:.1f}/100\n"
            f"Strengths: {strengths}\n"
            f"Limited evidence / gaps: {gaps}\n"
            f"Not evidenced / missing info: {missing_info}\n\n"
            f"Evidence Digest:\n{evidence_digest}"
        )
        return self.generate_structured(prompt, LLMScreeningNarrative)
