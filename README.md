# AI-Powered Resume Screening Agent

A modular, explainable, recruiter-facing prototype built for the **AI-Powered Resume Screening Agent** mini-project assignment. It ingests multiple PDF resumes and a job description (JD), extracts structured evidence via parallel evaluation modules, branches explicitly on evidence sufficiency, computes a configurable weighted score, and presents transparent screening reports for **human-in-the-loop recruiter review**.

## System Architecture

```mermaid
flowchart TD
    R[Recruiter] --> UP["Resume Upload (Multiple PDFs)"]
    R --> JD["Job Description Input"]
    UP --> RP["Resume Parser (PyMuPDF + pdfplumber)"]
    JD --> JDA["Job Description Analyzer"]
    RP --> AG["AI Screening Agent"]
    JDA --> AG
    AG --> M1["Skill Matching (Parallel)"]
    AG --> M2["Experience Analysis (Parallel)"]
    AG --> M3["Requirement Evaluation (Parallel)"]
    M1 --> DEC{"Evidence Sufficient?"}
    M2 --> DEC
    M3 --> DEC
    DEC -- Yes --> Y["Compare Evidence Against Requirements"]
    DEC -- "No / Unclear" --> N["Flag Missing / Unclear Evidence"]
    Y --> SC["Weighted Scoring Engine (40/25/15/15/5)"]
    N --> SC
    SC --> RG["Report Generator (JSON + Markdown + Comparison)"]
    RG --> HR["Human Recruiter Review"]
```

## Key Features

- **Multi-PDF Resume Ingestion** — PyMuPDF (`fitz`) primary parser with `pdfplumber` fallback, section segmentation, experience duration extraction, and certification detection.
- **Job Description Analyzer** — Separates essential vs. desirable skills, experience requirements, responsibilities, qualifications, and certifications while excluding non-job-related terms.
- **Parallel Evaluation Modules** — `ThreadPoolExecutor` runs **Skill Matching**, **Experience Analysis**, and **Requirement Evaluation** concurrently.
- **Explicit Evidence Sufficiency Branching** — Distinguishes **`Yes`** (direct evidence comparison) from **`No / Unclear`** (flagging limited or missing mentions).
- **Absence of Evidence ≠ Lack of Skill** — Unmentioned skills are labeled **`Not evidenced / Insufficient information`**, never treated as proof a candidate lacks the skill.
- **Configurable Weighted Scoring** — Defaults to `Technical Skills 40%`, `Relevant Experience 25%`, `Project Experience 15%`, `Role Alignment 15%`, `Relevant Certifications 5%` with live slider adjustment and auto-normalization.
- **Dual Evaluation Modes**
  - **Offline / Local Evidence-Based Engine** (default; works out of the box with zero API key required).
  - **Optional Gemini API Enhancement** — Set `GEMINI_API_KEY` (or paste it in the Streamlit sidebar) to use the current `google-genai` Interactions API (`gemini-helium`) with strict Pydantic structured JSON outputs and `store=False` for candidate privacy.
- **Candidate Comparison View** — Side-by-side table, grouped bar chart, radar overlay, CSV export, and JSON bundle export.
- **Responsible AI Guardrails** — Redacts email, phone, age/DOB, gender, marital status, nationality, religion, and government IDs prior to evaluation; filters out protected/subjective JD traits; enforces neutral, non-automated-decision language; keeps humans solely responsible for hiring decisions.

## Project Structure

```text
resume_screening_agent/
├── app.py                        # Streamlit Recruiter Workbench UI
├── requirements.txt              # Python dependencies
├── .env.example                  # Optional Gemini API configuration
├── src/
│   ├── schemas.py                # Pydantic models
│   ├── responsible_ai.py         # PII/trait redaction & bias guardrails
│   ├── resume_parser.py          # Multi-PDF parser (PyMuPDF + pdfplumber)
│   ├── jd_analyzer.py            # Job Description Analyzer
│   ├── agent_tools.py            # Parallel evaluation modules & evidence tools
│   ├── llm_client.py             # Optional Gemini Interactions API wrapper
│   ├── scoring_engine.py         # Configurable weighted scoring engine
│   ├── screening_agent.py        # Workflow orchestrator & branching diamond
│   └── report_generator.py       # JSON, Markdown & comparison DataFrame export
├── scripts/
│   └── generate_samples.py       # Generates synthetic sample PDF resumes & JDs
├── samples/
│   ├── resumes/                  # 5 synthetic demo PDF resumes
│   └── job_descriptions/         # DevOps Engineer & AI/ML Engineer JDs
└── tests/
    └── test_pipeline.py          # End-to-end pytest suite
```

## Quick Start

```bash
cd resume_screening_agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Regenerate sample PDFs and JDs
python scripts/generate_samples.py

# Run automated tests
pytest -v

# Launch the Streamlit UI
streamlit run app.py
```

### Optional: Enable Gemini API
Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, or enter your key directly in the Streamlit sidebar:

```bash
cp .env.example .env
# Edit .env to add GEMINI_API_KEY=...
```

> **Note:** All sample resumes in `samples/resumes/` are **synthetic demo data** generated purely for testing and demonstration.
