"""Streamlit Recruiter Workbench for the AI-Powered Resume Screening Agent."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.jd_analyzer import analyze_job_description
from src.llm_client import DEFAULT_GEMINI_MODEL, GeminiClientWrapper
from src.report_generator import (
    build_comparison_dataframe,
    report_to_json,
    report_to_markdown,
    reports_bundle_to_json,
)
from src.resume_parser import parse_resume_pdf
from src.schemas import (
    AnalyzedJobDescription,
    EvidenceStatus,
    ScoringWeights,
    ScreeningReport,
)
from src.screening_agent import screen_candidate

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_RESUMES_DIR = BASE_DIR / "samples" / "resumes"
SAMPLES_JDS_DIR = BASE_DIR / "samples" / "job_descriptions"

st.set_page_config(
    page_title="AI Resume Screening Agent",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, high-readability custom styling
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
      .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
      }
      .hero-card h1 { margin: 0 0 0.25rem 0; font-size: 1.65rem; font-weight: 700; color: #ffffff; }
      .hero-card p { margin: 0; font-size: 0.94rem; color: #cbd5e1; }
      .metric-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
      }
      .metric-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }
      .metric-val { font-size: 1.45rem; font-weight: 700; color: #0f172a; margin-top: 0.15rem; }
      .badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.35rem;
      }
      .b-strong { background: #dcfce7; color: #166534; }
      .b-found { background: #dbeafe; color: #1e40af; }
      .b-limited { background: #fef3c7; color: #92400e; }
      .b-missing { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
      .quote-box {
        background: #f8fafc;
        border-left: 3px solid #2563eb;
        padding: 0.4rem 0.7rem;
        font-size: 0.86rem;
        color: #334155;
        margin: 0.25rem 0;
        border-radius: 0 6px 6px 0;
      }
      .ethics-banner {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e3a8a;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-size: 0.86rem;
        margin: 0.5rem 0 1rem 0;
      }
      .step-card {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.6rem 0.85rem;
        margin-bottom: 0.45rem;
        background: #ffffff;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _status_badge_html(status: EvidenceStatus) -> str:
    cls_map = {
        EvidenceStatus.STRONG_EVIDENCE: "b-strong",
        EvidenceStatus.EVIDENCE_FOUND: "b-found",
        EvidenceStatus.LIMITED_EVIDENCE: "b-limited",
        EvidenceStatus.NOT_EVIDENCED: "b-missing",
    }
    return f'<span class="badge {cls_map[status]}">{status.value}</span>'


def _load_sample_jds() -> Dict[str, str]:
    jds: Dict[str, str] = {}
    if SAMPLES_JDS_DIR.exists():
        for p in sorted(SAMPLES_JDS_DIR.glob("*.txt")):
            label = p.stem.replace("_", " ").title()
            jds[label] = p.read_text(encoding="utf-8")
    return jds


def _load_sample_resumes_for_preset(preset: str) -> List[Tuple[str, bytes]]:
    if not SAMPLES_RESUMES_DIR.exists():
        return []
    files = sorted(SAMPLES_RESUMES_DIR.glob("*.pdf"))
    if preset == "devops":
        selected = [f for f in files if any(k in f.name for k in ("john_doe", "jane_smith", "alex_kumar"))]
    elif preset == "aiml":
        selected = [f for f in files if any(k in f.name for k in ("priya_nair", "rohan_mehta", "alex_kumar"))]
    else:
        selected = files
    return [(f.name, f.read_bytes()) for f in selected]


def _init_state() -> None:
    defaults = {
        "reports": [],
        "analyzed_jd": None,
        "jd_text": "",
        "loaded_sample_pdfs": [],
        "sample_label": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_sidebar() -> Tuple[ScoringWeights, GeminiClientWrapper, bool, float]:
    st.sidebar.header("⚙️ Agent Configuration")

    # LLM settings
    st.sidebar.subheader("Evaluation Engine")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.sidebar.text_input(
        "Gemini API Key (optional)",
        value=env_key,
        type="password",
        help="When provided, uses Gemini Interactions API for structured JD parsing & summary synthesis. Without a key, runs offline with the deterministic evidence engine.",
    )
    model_name = st.sidebar.text_input(
        "Gemini Model",
        value=DEFAULT_GEMINI_MODEL,
        help="Current default model: gemini-helium",
    )
    llm_client = GeminiClientWrapper(api_key=api_key, model=model_name)
    if llm_client.is_available:
        st.sidebar.success(f"Gemini mode ready (`{llm_client.model}`)")
    else:
        st.sidebar.info("Offline mode: Local Evidence-Based Engine")

    st.sidebar.divider()
    st.sidebar.subheader("Scoring Weights (Section 7)")
    if st.sidebar.button("Reset to Default Weights (40/25/15/15/5)", width="stretch"):
        st.session_state["w_tech"] = 40
        st.session_state["w_exp"] = 25
        st.session_state["w_proj"] = 15
        st.session_state["w_role"] = 15
        st.session_state["w_cert"] = 5

    w_tech = st.sidebar.slider("Technical Skills (%)", 0, 100, st.session_state.get("w_tech", 40), key="w_tech")
    w_exp = st.sidebar.slider("Relevant Experience (%)", 0, 100, st.session_state.get("w_exp", 25), key="w_exp")
    w_proj = st.sidebar.slider("Project Experience (%)", 0, 100, st.session_state.get("w_proj", 15), key="w_proj")
    w_role = st.sidebar.slider("Role Alignment (%)", 0, 100, st.session_state.get("w_role", 15), key="w_role")
    w_cert = st.sidebar.slider("Relevant Certifications (%)", 0, 100, st.session_state.get("w_cert", 5), key="w_cert")

    total_w = w_tech + w_exp + w_proj + w_role + w_cert
    if total_w == 0:
        st.sidebar.error("At least one weight must be above 0%.")
        weights = ScoringWeights()
    else:
        weights = ScoringWeights(
            technical_skills=float(w_tech),
            relevant_experience=float(w_exp),
            project_experience=float(w_proj),
            role_alignment=float(w_role),
            relevant_certifications=float(w_cert),
        )
        if total_w == 100:
            st.sidebar.caption(f"Total weight: **{total_w}%** (exact)")
        else:
            st.sidebar.warning(f"Total weight: **{total_w}%** — auto-normalized to 100% during scoring.")

    st.sidebar.divider()
    st.sidebar.subheader("Decision & Guardrails")
    threshold_pct = st.sidebar.slider(
        "Evidence Sufficiency Threshold (%)",
        min_value=30,
        max_value=100,
        value=65,
        step=5,
        help="Minimum % of essential criteria that must have solid evidence for the 'Yes' branch.",
    )
    redact_pii = st.sidebar.checkbox(
        "Redact PII & Protected Traits",
        value=True,
        help="Strips emails, phone numbers, age/DOB, gender, marital status, nationality, religion, and government IDs before evaluation.",
    )
    return weights, llm_client, redact_pii, threshold_pct / 100.0


def _render_screen_tab(
    weights: ScoringWeights,
    llm_client: GeminiClientWrapper,
    redact_pii: bool,
    threshold: float,
) -> None:
    sample_jds = _load_sample_jds()

    st.markdown(
        '<div class="ethics-banner">'
        "<strong>Human-in-the-Loop Guarantee:</strong> This prototype assists recruiters by summarizing "
        "traceable resume evidence against job-related criteria only. Missing mentions are flagged as "
        "<em>Not evidenced / Insufficient information</em>, never proof a candidate lacks a skill. "
        "No automated hiring or rejection decisions are made.</div>",
        unsafe_allow_html=True,
    )

    col_preset1, col_preset2, col_preset3 = st.columns(3)
    with col_preset1:
        if st.button("🚀 Load DevOps Demo (3 PDFs + JD)", width="stretch"):
            st.session_state["jd_text"] = sample_jds.get("Devops Engineer Jd", "")
            st.session_state["loaded_sample_pdfs"] = _load_sample_resumes_for_preset("devops")
            st.session_state["sample_label"] = "DevOps Demo (John Doe, Jane Smith, Alex Kumar)"
    with col_preset2:
        if st.button("🤖 Load AI/ML Demo (3 PDFs + JD)", width="stretch"):
            st.session_state["jd_text"] = sample_jds.get("Ai Ml Engineer Jd", "")
            st.session_state["loaded_sample_pdfs"] = _load_sample_resumes_for_preset("aiml")
            st.session_state["sample_label"] = "AI/ML Demo (Priya Nair, Rohan Mehta, Alex Kumar)"
    with col_preset3:
        if st.button("🧹 Clear Loaded Inputs", width="stretch"):
            st.session_state["loaded_sample_pdfs"] = []
            st.session_state["sample_label"] = ""
            st.session_state["jd_text"] = ""
            st.session_state["reports"] = []
            st.session_state["analyzed_jd"] = None

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("1. Upload Candidate Resumes (PDF)")
        uploaded_files = st.file_uploader(
            "Select one or more PDF resumes",
            type=["pdf"],
            accept_multiple_files=True,
            help="Supports multi-PDF batch screening with PyMuPDF + pdfplumber fallback.",
        )
        if uploaded_files:
            st.success(f"{len(uploaded_files)} uploaded PDF(s) ready.")
        elif st.session_state["loaded_sample_pdfs"]:
            names = ", ".join(name for name, _ in st.session_state["loaded_sample_pdfs"])
            st.info(f"Using sample dataset: **{st.session_state['sample_label']}**\n\nFiles: `{names}`")
        else:
            st.caption("Upload your own PDFs above or click one of the quick demo buttons.")

    with right:
        st.subheader("2. Job Description (JD)")
        jd_text = st.text_area(
            "Paste the target Job Description",
            value=st.session_state["jd_text"],
            height=240,
            placeholder="Paste role title, required skills, experience, responsibilities, and qualifications...",
        )
        st.session_state["jd_text"] = jd_text

    run_clicked = st.button("▶️ Run AI Screening Agent", type="primary", width="stretch")
    if run_clicked:
        pdf_inputs: List[Tuple[str, bytes]] = []
        if uploaded_files:
            pdf_inputs = [(f.name, f.getvalue()) for f in uploaded_files]
        elif st.session_state["loaded_sample_pdfs"]:
            pdf_inputs = st.session_state["loaded_sample_pdfs"]

        if not pdf_inputs:
            st.error("Please upload at least one PDF resume or load a demo preset.")
            return
        if not jd_text.strip():
            st.error("Please enter a Job Description before screening.")
            return

        with st.spinner("Analyzing JD requirements and running parallel screening modules..."):
            analyzed_jd = analyze_job_description(jd_text, llm_client=llm_client)
            reports: List[ScreeningReport] = []
            progress = st.progress(0.0, text="Parsing resumes...")
            for idx, (fname, fbytes) in enumerate(pdf_inputs, start=1):
                parsed = parse_resume_pdf(fbytes, filename=fname, redact_pii=redact_pii)
                rep = screen_candidate(
                    resume=parsed,
                    jd=analyzed_jd,
                    weights=weights,
                    llm_client=llm_client,
                    redact_pii=redact_pii,
                    evidence_threshold=threshold,
                )
                reports.append(rep)
                progress.progress(idx / len(pdf_inputs), text=f"Screened {parsed.candidate_name} ({idx}/{len(pdf_inputs)})")
            progress.empty()

            st.session_state["analyzed_jd"] = analyzed_jd
            st.session_state["reports"] = reports

        st.success(
            f"Screening complete! Evaluated **{len(reports)} candidate(s)** for **{analyzed_jd.role_title}**. "
            "Open **Comparison View** or **Individual Reports** above to review findings."
        )

    # Show extracted JD breakdown if available
    analyzed_jd: AnalyzedJobDescription | None = st.session_state.get("analyzed_jd")
    if analyzed_jd:
        with st.expander("📋 Extracted Job Description Criteria", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Role Title:** " + analyzed_jd.role_title)
                st.markdown(
                    "**Min. Experience:** "
                    + (f"{analyzed_jd.required_years_experience:g}+ years" if analyzed_jd.required_years_experience else "Not specified")
                )
                st.markdown(f"**Analyzer Mode:** `{analyzed_jd.analysis_mode}`")
            with c2:
                st.markdown("**Essential Skills:**")
                st.write(", ".join(analyzed_jd.essential_skills) or "None detected")
                st.markdown("**Desirable Skills:**")
                st.write(", ".join(analyzed_jd.desirable_skills) or "None detected")
            with c3:
                st.markdown("**Certifications Referenced:**")
                st.write(", ".join(analyzed_jd.certifications) or "None specified")
                st.markdown(f"**Responsibilities Extracted:** {len(analyzed_jd.responsibilities)}")
            if analyzed_jd.excluded_non_job_terms:
                st.warning(
                    "Responsible AI filter excluded non-job/protected terms from scoring: "
                    + ", ".join(analyzed_jd.excluded_non_job_terms)
                )


def _render_comparison_tab() -> None:
    reports: List[ScreeningReport] = st.session_state.get("reports", [])
    if not reports:
        st.info("Run screening in the **Screen Candidates** tab to view side-by-side comparisons.")
        return

    df = build_comparison_dataframe(reports)
    st.subheader(f"Side-by-Side Candidate Comparison — {reports[0].role_title}")
    st.caption(
        "Illustrative weighted scores sorted highest to lowest to assist recruiter triage. "
        "Always inspect verbatim evidence and flagged missing items before making decisions."
    )

    # Summary KPI strip
    k1, k2, k3, k4 = st.columns(4)
    avg_score = df["Score"].mean()
    suff_count = sum(1 for r in reports if r.evidence_sufficient)
    with k1:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Candidates Screened</div><div class="metric-val">{len(reports)}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Average Score</div><div class="metric-val">{avg_score:.1f}</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Sufficient Evidence (Yes)</div><div class="metric-val">{suff_count} / {len(reports)}</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Pending Human Review</div><div class="metric-val">{sum(1 for r in reports if r.recruiter_review.decision == "Pending Human Review")}</div></div>', unsafe_allow_html=True)

    st.markdown("")
    summary_cols = [
        "Candidate", "Score", "Experience (yrs)", "Evidence Sufficient",
        "Evidence Highlights", "Gap / Limitation", "Recruiter Status",
    ]
    st.dataframe(
        df[summary_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Illustrative Score", format="%.1f / 100", min_value=0, max_value=100
            )
        },
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        crit_cols = [
            "Technical Skills", "Relevant Experience", "Project Experience",
            "Role Alignment", "Certifications",
        ]
        melted = df.melt(
            id_vars=["Candidate"],
            value_vars=crit_cols,
            var_name="Criterion",
            value_name="Raw Score",
        )
        fig_bar = px.bar(
            melted,
            x="Criterion",
            y="Raw Score",
            color="Candidate",
            barmode="group",
            title="Criterion Scores by Candidate (0–100)",
            range_y=[0, 105],
        )
        fig_bar.update_layout(height=360, legend_title_text="")
        st.plotly_chart(fig_bar, width="stretch")

    with chart_right:
        fig_radar = go.Figure()
        for _, row in df.iterrows():
            vals = [row[c] for c in crit_cols]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=crit_cols + [crit_cols[0]],
                    fill="toself",
                    name=f"{row['Candidate']} ({row['Score']:.1f})",
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title="Multi-Criterion Profile Overlay",
            height=360,
        )
        st.plotly_chart(fig_radar, width="stretch")

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Comparison Table (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="candidate_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇️ Download All Screening Reports (JSON Bundle)",
            data=reports_bundle_to_json(reports).encode("utf-8"),
            file_name="screening_reports_bundle.json",
            mime="application/json",
            width="stretch",
        )


def _render_individual_tab() -> None:
    reports: List[ScreeningReport] = st.session_state.get("reports", [])
    if not reports:
        st.info("Run screening in the **Screen Candidates** tab to inspect individual candidate reports.")
        return

    sorted_reports = sorted(reports, key=lambda r: r.score_breakdown.total_score, reverse=True)
    options = {
        f"{r.candidate_name} — {r.score_breakdown.total_score:.1f}/100 ({r.filename})": r
        for r in sorted_reports
    }
    choice = st.selectbox("Select Candidate Report", list(options.keys()))
    report = options[choice]

    # Headline Card
    h1, h2, h3, h4 = st.columns([2, 1, 1.3, 1.2])
    with h1:
        st.markdown(f"### {report.candidate_name}")
        st.caption(f"Role: **{report.role_title}** | Source: `{report.filename}` | Engine: `{report.analysis_mode}`")
    with h2:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Weighted Score</div>'
            f'<div class="metric-val">{report.score_breakdown.total_score:.1f} / 100</div></div>',
            unsafe_allow_html=True,
        )
    with h3:
        branch_color = "#166534" if report.evidence_sufficient else "#92400e"
        branch_bg = "#dcfce7" if report.evidence_sufficient else "#fef3c7"
        branch_lbl = "Yes — Sufficient" if report.evidence_sufficient else "No / Unclear"
        st.markdown(
            f'<div class="metric-box" style="background:{branch_bg};">'
            f'<div class="metric-label" style="color:{branch_color};">Evidence Branch</div>'
            f'<div class="metric-val" style="font-size:1.1rem;color:{branch_color};">{branch_lbl}</div></div>',
            unsafe_allow_html=True,
        )
    with h4:
        yrs_txt = f"{report.stated_years_experience:g} yrs" if report.stated_years_experience is not None else "Not evidenced"
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Experience Stated</div>'
            f'<div class="metric-val" style="font-size:1.25rem;">{yrs_txt}</div></div>',
            unsafe_allow_html=True,
        )

    if report.parse_warnings:
        for w in report.parse_warnings:
            st.warning(w)

    st.markdown("#### AI Summary (For Human Recruiter Review)")
    st.info(report.ai_summary)

    # Score Breakdown
    st.markdown("#### Weighted Score Breakdown")
    st.code(report.score_breakdown.formula_explanation, language="text")
    crit_rows = [
        {
            "Criterion": c.criterion_label,
            "Raw Score (0-100)": c.raw_score,
            "Configured Weight (%)": c.configured_weight_pct,
            "Normalized Weight (%)": c.normalized_weight_pct,
            "Weighted Points": c.weighted_contribution,
            "Rationale": c.rationale,
        }
        for c in report.score_breakdown.criteria
    ]
    st.dataframe(crit_rows, width="stretch", hide_index=True)

    # Evidence Tabs inside Report
    sub_skills, sub_gaps, sub_trace, sub_json = st.tabs(
        ["🔍 Skill & Requirement Evidence", "⚠️ Gaps & Follow-Up", "🔀 Workflow Trace & Ethics", "🧾 Raw JSON"]
    )

    with sub_skills:
        st.markdown("##### Technical Skill Evidence")
        for item in report.skill_evidence:
            with st.container():
                st.markdown(
                    f"**{item.criterion}** `({item.priority.value})` &nbsp; {_status_badge_html(item.status)}",
                    unsafe_allow_html=True,
                )
                st.caption(item.explanation)
                for q in item.evidence_quotes:
                    st.markdown(f'<div class="quote-box">“{q}”</div>', unsafe_allow_html=True)

        st.markdown("##### Experience & Project Evidence")
        for item in report.experience_evidence:
            st.markdown(
                f"**{item.criterion}** &nbsp; {_status_badge_html(item.status)}",
                unsafe_allow_html=True,
            )
            st.caption(item.explanation)
            for q in item.evidence_quotes:
                st.markdown(f'<div class="quote-box">“{q}”</div>', unsafe_allow_html=True)

        st.markdown("##### Role Responsibilities & Certifications")
        for item in report.requirement_evidence:
            st.markdown(
                f"**{item.criterion}** &nbsp; {_status_badge_html(item.status)}",
                unsafe_allow_html=True,
            )
            st.caption(item.explanation)
            for q in item.evidence_quotes:
                st.markdown(f'<div class="quote-box">“{q}”</div>', unsafe_allow_html=True)

    with sub_gaps:
        g_col, m_col = st.columns(2)
        with g_col:
            st.markdown("##### Limited Evidence (Needs Verification)")
            if report.identified_gaps:
                for g in report.identified_gaps:
                    st.warning(g)
            else:
                st.success("No limited-evidence gaps flagged.")
        with m_col:
            st.markdown("##### Not Evidenced / Insufficient Information")
            if report.unclear_or_missing_items:
                for m in report.unclear_or_missing_items:
                    st.info(m)
            else:
                st.success("All evaluated criteria have at least partial mentions.")

        st.markdown("##### Suggested Recruiter Follow-Up Questions")
        for idx, q in enumerate(report.follow_up_questions, start=1):
            st.markdown(f"{idx}. {q}")

    with sub_trace:
        st.markdown("##### Agent Workflow Execution Trace")
        for step in report.workflow_trace:
            icon = {
                "branched_yes": "🟢",
                "branched_no": "🟡",
                "flagged": "🚩",
                "reconverged": "🔗",
            }.get(step.status, "✅")
            dur = f" <em>({step.duration_ms:.1f} ms)</em>" if step.duration_ms > 0 else ""
            st.markdown(
                f'<div class="step-card"><strong>{icon} {step.stage}</strong>{dur}<br>'
                f'<span style="color:#475569;font-size:0.88rem;">{step.detail}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("##### Responsible AI Audit")
        audit = report.responsible_ai_audit
        st.json(audit.model_dump(mode="json"))

    with sub_json:
        st.code(report_to_json(report), language="json")

    st.divider()
    # Human Recruiter Review Controls
    st.markdown("#### 👤 Human Recruiter Review Controls")
    st.caption("Final screening decisions remain strictly with a human recruiter.")
    rv1, rv2 = st.columns([1, 2])
    with rv1:
        decisions = [
            "Pending Human Review",
            "Shortlist for Recruiter Call",
            "Request Additional Information",
            "Keep on File",
            "Not Proceeding (Human Decision)",
        ]
        cur_idx = decisions.index(report.recruiter_review.decision) if report.recruiter_review.decision in decisions else 0
        new_decision = st.selectbox("Recruiter Status", decisions, index=cur_idx, key=f"dec_{report.report_id}")
        reviewer = st.text_input("Reviewer Name", value=report.recruiter_review.reviewer_name, key=f"rev_{report.report_id}")
    with rv2:
        notes = st.text_area(
            "Recruiter Notes",
            value=report.recruiter_review.notes,
            height=115,
            placeholder="Record interview notes, clarification points, or context...",
            key=f"note_{report.report_id}",
        )
    if st.button("💾 Save Recruiter Review", key=f"save_{report.report_id}"):
        report.recruiter_review.decision = new_decision
        report.recruiter_review.reviewer_name = reviewer.strip()
        report.recruiter_review.notes = notes.strip()
        report.recruiter_review.reviewed_at = datetime.now(timezone.utc).isoformat()
        st.success(f"Saved human review status: **{new_decision}**")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download Individual Report (JSON)",
            data=report_to_json(report).encode("utf-8"),
            file_name=f"{report.candidate_name.lower().replace(' ', '_')}_report.json",
            mime="application/json",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Download Individual Report (Markdown)",
            data=report_to_markdown(report).encode("utf-8"),
            file_name=f"{report.candidate_name.lower().replace(' ', '_')}_report.md",
            mime="text/markdown",
            width="stretch",
        )


def _render_architecture_tab() -> None:
    st.subheader("System Architecture & Agent Workflow")
    st.markdown(
        """
This prototype implements the exact architecture specified in the **AI-Powered Resume Screening Agent** mini-project assignment:

1. **Dual Independent Ingestion Pipelines**
   - **Resume Parser (`src/resume_parser.py`)** — Extracts text from multiple PDFs using PyMuPDF (with `pdfplumber` fallback), splits sections, detects experience duration & certifications, and optionally redacts PII & protected traits.
   - **Job Description Analyzer (`src/jd_analyzer.py`)** — Extracts essential/desirable skills, minimum experience, responsibilities, qualifications, and certifications into structured criteria while filtering out non-job-related terms.
2. **AI Screening Agent (`src/screening_agent.py`)**
   - Executes **3 parallel evaluation modules** via `ThreadPoolExecutor`:
     - **Skill Matching**
     - **Experience Analysis**
     - **Requirement Evaluation**
3. **Decision Diamond (`Evidence Sufficient?`)**
   - **Yes Branch:** Compare evidence directly against requirements.
   - **No / Unclear Branch:** Flag *Limited evidence* and *Not evidenced / Insufficient information* items (never equating absence of mention with lack of skill).
4. **Reconvergence, Weighted Scoring & Reporting**
   - **Scoring Engine (`src/scoring_engine.py`)** — Applies configurable weights (default: **40% / 25% / 15% / 15% / 5%**) with automatic normalization and formula transparency.
   - **Report Generator (`src/report_generator.py`)** — Produces structured JSON, readable Markdown reports, and side-by-side comparison CSV/charts.
   - **Recruiter Review** — Human-in-the-loop review controls; no automated hiring or rejection.

#### Responsible AI Commitments
- Evaluates **job-related criteria only**.
- Redacts emails, phone numbers, age/DOB, gender, marital status, nationality, religion, and government IDs before evaluation.
- Never infers personality, honesty, or cultural fit.
- Explains every score with verbatim, traceable resume quotes.
- Keeps a human recruiter solely responsible for hiring decisions.
        """
    )


def main() -> None:
    _init_state()
    st.markdown(
        """
        <div class="hero-card">
          <h1>📄 AI-Powered Resume Screening Agent</h1>
          <p>Explainable, evidence-grounded candidate screening with configurable weighted scoring, parallel evaluation modules, and human-in-the-loop recruiter review.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    weights, llm_client, redact_pii, threshold = _render_sidebar()

    tab_screen, tab_compare, tab_individual, tab_arch = st.tabs(
        ["📥 Screen Candidates", "📊 Comparison View", "📝 Individual Reports", "🏗️ Architecture & Ethics"]
    )
    with tab_screen:
        _render_screen_tab(weights, llm_client, redact_pii, threshold)
    with tab_compare:
        _render_comparison_tab()
    with tab_individual:
        _render_individual_tab()
    with tab_arch:
        _render_architecture_tab()


if __name__ == "__main__":
    main()
