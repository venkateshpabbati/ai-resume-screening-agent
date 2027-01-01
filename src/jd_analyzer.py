"""Independent Job Description Analyzer module.

Extracts essential & desirable skills, required experience, responsibilities,
qualifications, and certifications into structured evaluation criteria.
Uses Gemini structured output when configured, with a strong deterministic fallback.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from src.llm_client import GeminiClientWrapper
from src.responsible_ai import filter_job_related_terms
from src.schemas import AnalyzedJobDescription, JobRequirement, RequirementPriority

# Curated cross-domain technical taxonomy for accurate local extraction (DevOps, Cloud, AI/ML, Data, SWE)
SKILL_SYNONYMS: Dict[str, List[str]] = {
    "AWS": ["aws", "amazon web services", "ec2", "s3", "eks", "iam", "lambda", "cloudformation", "vpc"],
    "GCP": ["gcp", "google cloud", "google cloud platform", "gke", "cloud run", "bigquery", "vertex ai"],
    "Azure": ["azure", "aks", "azure devops", "arm templates"],
    "Kubernetes": ["kubernetes", "k8s", "helm", "eks", "gke", "aks"],
    "Docker": ["docker", "containerization", "containers", "dockerfile"],
    "Terraform": ["terraform", "iac", "infrastructure as code", "hcl"],
    "Ansible": ["ansible", "configuration management"],
    "Jenkins": ["jenkins", "jenkinsfile"],
    "GitHub Actions": ["github actions", "gh actions"],
    "GitLab CI": ["gitlab ci", "gitlab-ci", "gitlab ci/cd"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous deployment", "continuous delivery", "pipeline"],
    "Linux": ["linux", "ubuntu", "centos", "rhel", "bash", "shell scripting"],
    "Prometheus": ["prometheus"],
    "Grafana": ["grafana"],
    "Observability / Monitoring": ["observability", "monitoring", "datadog", "elk", "splunk", "opentelemetry", "cloudwatch"],
    "Git": ["git", "github", "gitlab", "bitbucket"],
    "Python": ["python", "pytest", "pydantic"],
    "Go": ["golang", "go programming"],
    "Java": ["java", "spring boot", "spring"],
    "JavaScript / TypeScript": ["javascript", "typescript", "node.js", "nodejs"],
    "React": ["react", "react.js", "next.js", "nextjs"],
    "SQL": ["sql", "postgresql", "postgres", "mysql", "sqlite"],
    "NoSQL": ["nosql", "mongodb", "firestore", "dynamodb", "redis"],
    "REST APIs": ["rest api", "restful", "fastapi", "flask", "django", "openapi"],
    "Microservices": ["microservices", "distributed systems", "grpc"],
    "Networking": ["networking", "tcp/ip", "dns", "load balancer", "ingress", "nginx", "vpc"],
    "Security / DevSecOps": ["devsecops", "security", "rbac", "iam", "vault", "owasp", "sast", "dast", "tls"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "keras"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "LLMs / Generative AI": ["llm", "llms", "large language model", "generative ai", "genai", "rag", "langchain", "prompt engineering", "transformers"],
    "NLP": ["nlp", "natural language processing", "spacy", "hugging face", "huggingface"],
    "MLOps": ["mlops", "mlflow", "kubeflow", "model deployment", "model monitoring", "feature store"],
    "Data Engineering": ["spark", "airflow", "etl", "data pipeline", "kafka", "dbt", "snowflake"],
    "Pandas / NumPy": ["pandas", "numpy"],
    "Streamlit": ["streamlit"],
    "Agile / Scrum": ["agile", "scrum", "kanban", "jira"],
    "CloudFormation": ["cloudformation"],
    "ArgoCD": ["argocd", "argo cd", "gitops"],
}

_KNOWN_CERT_TERMS = [
    "AWS Certified Solutions Architect",
    "AWS Certified DevOps Engineer",
    "CKA",
    "CKAD",
    "CKS",
    "Terraform Associate",
    "HashiCorp Certified",
    "Google Cloud Certified",
    "Professional Cloud Architect",
    "Azure Administrator",
    "AZ-104",
    "AZ-400",
    "Docker Certified Associate",
    "RHCSA",
    "RHCE",
    "CompTIA Security+",
    "CISSP",
    "PMP",
    "TensorFlow Developer Certificate",
]


def _split_jd_lines_by_priority(jd_text: str) -> Tuple[str, str, List[str], List[str]]:
    """Separate essential vs desirable sections, responsibilities, and qualifications."""
    essential_lines: List[str] = []
    desirable_lines: List[str] = []
    responsibility_lines: List[str] = []
    qualification_lines: List[str] = []

    mode = "essential"
    for raw_line in jd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower().rstrip(":")
        if any(
            h in low
            for h in ["nice to have", "nice-to-have", "preferred", "bonus", "desirable", "plus"]
        ) and len(low) < 55:
            mode = "desirable"
            continue
        if any(
            h in low
            for h in ["responsibilit", "what you'll do", "duties", "key deliverables", "role overview"]
        ) and len(low) < 55:
            mode = "responsibilities"
            continue
        if any(
            h in low
            for h in ["qualification", "education", "degree", "certif"]
        ) and len(low) < 55:
            mode = "qualifications"
            continue
        if any(
            h in low
            for h in ["requirement", "must have", "must-have", "essential", "required skills", "skills"]
        ) and len(low) < 55:
            mode = "essential"
            continue

        cleaned = re.sub(r"^[•\-\*\d\.\)\s]+", "", line).strip()
        if not cleaned:
            continue
        if mode == "desirable":
            desirable_lines.append(cleaned)
        elif mode == "responsibilities":
            responsibility_lines.append(cleaned)
        elif mode == "qualifications":
            qualification_lines.append(cleaned)
        else:
            essential_lines.append(cleaned)

    return (
        "\n".join(essential_lines),
        "\n".join(desirable_lines),
        responsibility_lines,
        qualification_lines,
    )


def _extract_role_title(jd_text: str) -> str:
    lines = [ln.strip() for ln in jd_text.splitlines() if ln.strip()]
    for line in lines[:5]:
        m = re.match(r"(?i)^(?:job\s+title|role|position|title)\s*[:\-]\s*(.+)$", line)
        if m:
            return m.group(1).strip()
    if lines and len(lines[0]) <= 70:
        return re.sub(r"^[#\s]+", "", lines[0]).strip()
    return "Target Role"


def _extract_required_years(jd_text: str) -> Optional[float]:
    matches = re.findall(
        r"(?i)\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:-\s*\d{1,2}\s*)?(?:years|yrs)\s+(?:of\s+)?(?:relevant\s+|hands-on\s+|professional\s+)?(?:experience|exp)?",
        jd_text,
    )
    if matches:
        nums = [float(x) for x in matches if 0 < float(x) <= 25]
        if nums:
            return min(nums)
    return None


def _find_skills_in_text(text: str) -> List[str]:
    low = text.lower()
    matched: List[str] = []
    for canonical, aliases in SKILL_SYNONYMS.items():
        for alias in aliases:
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, low):
                matched.append(canonical)
                break
    return matched


def _find_certifications_in_text(text: str) -> List[str]:
    found: List[str] = []
    for cert in _KNOWN_CERT_TERMS:
        if re.search(rf"(?<![a-z0-9]){re.escape(cert)}(?![a-z0-9])", text, flags=re.I):
            found.append(cert)
    return found


def _build_structured_requirements(
    essential_skills: List[str],
    desirable_skills: List[str],
    required_years: Optional[float],
    responsibilities: List[str],
    qualifications: List[str],
    certifications: List[str],
) -> List[JobRequirement]:
    reqs: List[JobRequirement] = []
    for skill in essential_skills:
        reqs.append(
            JobRequirement(
                name=skill,
                category="technical_skill",
                priority=RequirementPriority.ESSENTIAL,
                keywords=SKILL_SYNONYMS.get(skill, [skill.lower()]),
            )
        )
    for skill in desirable_skills:
        reqs.append(
            JobRequirement(
                name=skill,
                category="technical_skill",
                priority=RequirementPriority.DESIRABLE,
                keywords=SKILL_SYNONYMS.get(skill, [skill.lower()]),
            )
        )
    if required_years is not None:
        reqs.append(
            JobRequirement(
                name=f"{required_years:g}+ years relevant experience",
                category="experience",
                priority=RequirementPriority.ESSENTIAL,
                keywords=[f"{int(required_years)} years"],
            )
        )
    for resp in responsibilities[:6]:
        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9+#/.\-]{2,}", resp)
            if w.lower() not in {"the", "and", "for", "with", "that", "from", "into", "using", "across", "ensure", "build", "work"}
        ]
        reqs.append(
            JobRequirement(
                name=resp[:120],
                category="responsibility",
                priority=RequirementPriority.ESSENTIAL,
                keywords=words[:8],
            )
        )
    for qual in qualifications[:4]:
        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9+#/.\-]{2,}", qual)
            if w.lower() not in {"the", "and", "for", "with", "degree", "required", "preferred"}
        ]
        reqs.append(
            JobRequirement(
                name=qual[:120],
                category="qualification",
                priority=RequirementPriority.DESIRABLE,
                keywords=words[:8],
            )
        )
    for cert in certifications:
        reqs.append(
            JobRequirement(
                name=cert,
                category="certification",
                priority=RequirementPriority.DESIRABLE,
                keywords=[cert.lower()],
            )
        )
    return reqs


def analyze_job_description(
    jd_text: str,
    llm_client: Optional[GeminiClientWrapper] = None,
) -> AnalyzedJobDescription:
    """Analyze a job description into structured evaluation criteria."""
    cleaned_jd = jd_text.strip()
    if not cleaned_jd:
        raise ValueError("Job description cannot be empty.")

    excluded_terms: List[str] = []

    # Try Gemini API first when configured
    if llm_client and llm_client.is_available:
        llm_res = llm_client.extract_jd(cleaned_jd)
        if llm_res and (llm_res.essential_skills or llm_res.responsibilities):
            ess, exc1 = filter_job_related_terms(llm_res.essential_skills)
            des, exc2 = filter_job_related_terms(llm_res.desirable_skills)
            resp, exc3 = filter_job_related_terms(llm_res.responsibilities)
            qual, exc4 = filter_job_related_terms(llm_res.qualifications)
            certs, exc5 = filter_job_related_terms(llm_res.certifications)
            excluded_terms = sorted(set(exc1 + exc2 + exc3 + exc4 + exc5))
            # Ensure desirable doesn't duplicate essential
            ess_low = {s.lower() for s in ess}
            des = [s for s in des if s.lower() not in ess_low]
            return AnalyzedJobDescription(
                role_title=llm_res.role_title or _extract_role_title(cleaned_jd),
                raw_text=cleaned_jd,
                essential_skills=ess,
                desirable_skills=des,
                required_years_experience=llm_res.required_years_experience
                or _extract_required_years(cleaned_jd),
                responsibilities=resp,
                qualifications=qual,
                certifications=certs,
                structured_requirements=_build_structured_requirements(
                    ess, des, llm_res.required_years_experience, resp, qual, certs
                ),
                excluded_non_job_terms=excluded_terms,
                analysis_mode=f"gemini:{llm_client.model}",
            )

    # Local deterministic analyzer (works offline / without API key)
    role_title = _extract_role_title(cleaned_jd)
    ess_text, des_text, resp_lines, qual_lines = _split_jd_lines_by_priority(cleaned_jd)
    required_years = _extract_required_years(cleaned_jd)

    all_skills_ess = _find_skills_in_text(ess_text + "\n" + "\n".join(resp_lines))
    all_skills_des = _find_skills_in_text(des_text)

    if not all_skills_ess and not all_skills_des:
        all_skills_ess = _find_skills_in_text(cleaned_jd)

    ess_low = {s.lower() for s in all_skills_ess}
    all_skills_des = [s for s in all_skills_des if s.lower() not in ess_low]

    certs = _find_certifications_in_text(cleaned_jd)

    # Filter out any non-job-related / protected / subjective criteria from raw lines
    ess_clean, exc1 = filter_job_related_terms(all_skills_ess)
    des_clean, exc2 = filter_job_related_terms(all_skills_des)
    resp_clean, exc3 = filter_job_related_terms(resp_lines)
    qual_clean, exc4 = filter_job_related_terms(qual_lines)
    certs_clean, exc5 = filter_job_related_terms(certs)

    # Also detect blocked terms mentioned anywhere in JD lines for transparency audit
    raw_lines = [ln.strip() for ln in cleaned_jd.splitlines() if ln.strip()]
    _, exc_raw = filter_job_related_terms(raw_lines)
    excluded_terms = sorted(set(exc1 + exc2 + exc3 + exc4 + exc5 + exc_raw))

    structured = _build_structured_requirements(
        ess_clean, des_clean, required_years, resp_clean, qual_clean, certs_clean
    )

    return AnalyzedJobDescription(
        role_title=role_title,
        raw_text=cleaned_jd,
        essential_skills=ess_clean,
        desirable_skills=des_clean,
        required_years_experience=required_years,
        responsibilities=resp_clean,
        qualifications=qual_clean,
        certifications=certs_clean,
        structured_requirements=structured,
        excluded_non_job_terms=excluded_terms,
        analysis_mode="local_evidence_engine",
    )
