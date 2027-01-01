"""Generate synthetic sample PDF resumes and job descriptions for testing & demos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "samples"
RESUMES_DIR = SAMPLES_DIR / "resumes"
JDS_DIR = SAMPLES_DIR / "job_descriptions"

JOB_DESCRIPTIONS: Dict[str, str] = {
    "devops_engineer_jd.txt": """Role: DevOps Engineer
Department: Cloud Platform & Infrastructure

Job Overview:
We are looking for a DevOps Engineer with 3+ years of experience building, automating, and operating reliable cloud infrastructure on AWS.

Required Skills:
- AWS (EC2, EKS, IAM, S3, VPC)
- Kubernetes and Helm deployments
- Docker containerization
- Terraform / Infrastructure as Code (IaC)
- CI/CD pipelines using Jenkins or GitHub Actions
- Linux administration and Bash scripting

Preferred / Nice to Have:
- Prometheus and Grafana observability
- ArgoCD / GitOps workflows
- DevSecOps and secrets management (Vault)

Key Responsibilities:
- Design and maintain scalable AWS infrastructure using Terraform.
- Manage Kubernetes clusters, container deployments, and Helm releases.
- Build and optimize automated CI/CD pipelines with Jenkins and Docker.
- Implement monitoring, alerting, and observability dashboards with Prometheus and Grafana.
- Partner with engineering teams to improve system reliability and incident response.

Qualifications & Certifications:
- Bachelor's degree in Computer Science, Engineering, or equivalent practical experience.
- AWS Certified Solutions Architect or CKA certification is a plus.
""",
    "ai_ml_engineer_jd.txt": """Role: AI / ML Engineer
Department: Applied AI

Job Overview:
We are hiring an AI / ML Engineer with 2+ years of hands-on experience building LLM-powered and NLP applications in Python.

Required Skills:
- Python, Pydantic, and FastAPI / REST APIs
- LLMs / Generative AI (RAG, prompt engineering, structured outputs)
- NLP (spaCy, Hugging Face, transformers)
- Docker and CI/CD deployment workflows
- PyTorch or Scikit-learn

Preferred / Nice to Have:
- GCP (Cloud Run, BigQuery, Vertex AI)
- Streamlit for interactive prototypes
- MLOps (MLflow, model monitoring)
- SQL / PostgreSQL

Key Responsibilities:
- Develop and evaluate document processing and NLP extraction pipelines in Python.
- Build reliable generative AI workflows with explainable structured outputs.
- Containerize ML services with Docker and deploy automated CI/CD pipelines.
- Monitor model quality, latency, and responsible AI guardrails in production.

Qualifications & Certifications:
- Degree in Computer Science, Data Science, or equivalent experience.
- Google Cloud Certified or TensorFlow Developer Certificate is a bonus.
""",
}

SYNTHETIC_RESUMES: List[Dict[str, object]] = [
    {
        "filename": "john_doe_devops.pdf",
        "name": "John Doe",
        "contact": "john.doe.demo@example.com | +1 555-0101 | Bengaluru, India",
        "sections": [
            (
                "Summary",
                [
                    "DevOps Engineer with 4 years of experience operating AWS cloud platforms, Kubernetes clusters, Docker containers, and Jenkins CI/CD pipelines for production web services."
                ],
            ),
            (
                "Technical Skills",
                [
                    "Cloud & Containers: AWS (EC2, EKS, S3, IAM, VPC), Kubernetes, Helm, Docker",
                    "CI/CD & Automation: Jenkins, GitHub Actions, Bash, Linux (Ubuntu), Git",
                    "IaC & Monitoring: Terraform (basic module exposure), Prometheus, Grafana",
                ],
            ),
            (
                "Work Experience",
                [
                    "DevOps Engineer | Nimbus Cloud Systems | 2022 - Present",
                    "- Managed multi-AZ AWS EKS Kubernetes clusters serving 40+ Docker microservices with Helm charts.",
                    "- Built and optimized automated Jenkins CI/CD pipelines, reducing release lead time by 55%.",
                    "- Implemented Prometheus and Grafana observability dashboards and alerting rules for SLA monitoring.",
                    "- Maintained Linux servers and IAM policies across staging and production VPC environments.",
                    "Junior Systems Engineer | Orbit Tech | 2021 - 2022",
                    "- Automated Docker image builds and deployment workflows using Jenkins and Bash scripts.",
                    "- Assisted with AWS EC2, S3 lifecycle configuration, and incident response runbooks.",
                ],
            ),
            (
                "Projects",
                [
                    "Zero-Downtime Kubernetes Migration: Migrated 18 legacy EC2 services into Docker containers on AWS EKS using Helm and Jenkins blue/green deployments.",
                    "Cluster Observability Stack: Deployed Prometheus and Grafana alerting stack monitoring CPU, latency, and error budgets across production Kubernetes namespaces.",
                ],
            ),
            (
                "Education",
                [
                    "B.Tech in Computer Science, Example Institute of Technology, 2021",
                ],
            ),
            (
                "Certifications",
                [
                    "AWS Certified Solutions Architect - Associate (2023)",
                ],
            ),
        ],
    },
    {
        "filename": "jane_smith_devops.pdf",
        "name": "Jane Smith",
        "contact": "jane.smith.demo@example.com | +1 555-0102 | Age: 29 | Gender: Female",
        "sections": [
            (
                "Summary",
                [
                    "Senior Cloud & DevOps Engineer with 6 years of experience architecting automated AWS infrastructure using Terraform, Kubernetes, CI/CD pipelines, and GitOps."
                ],
            ),
            (
                "Technical Skills",
                [
                    "Cloud & IaC: AWS (EC2, EKS, IAM, S3, VPC, CloudFormation), Terraform, Ansible",
                    "Containers & GitOps: Kubernetes, Helm, Docker, ArgoCD",
                    "CI/CD & Observability: Jenkins, GitHub Actions, GitLab CI, Prometheus, Grafana, Vault",
                    "OS & Scripting: Linux, Bash, Python, Git",
                ],
            ),
            (
                "Work Experience",
                [
                    "Senior DevOps Engineer | Vertex Platform Labs | 2021 - Present",
                    "- Designed modular Terraform Infrastructure as Code across 6 AWS accounts covering VPC, EKS, IAM, and S3.",
                    "- Operated production Kubernetes clusters with ArgoCD GitOps workflows and Helm release automation.",
                    "- Built Jenkins and GitHub Actions CI/CD pipelines with integrated Docker scanning and Vault secrets.",
                    "- Partnered with engineering squads on SRE reliability, incident response, and Prometheus/Grafana dashboards.",
                    "Cloud Infrastructure Engineer | Harbor Systems | 2019 - 2021",
                    "- Automated AWS provisioning using Terraform and Ansible on Linux environments.",
                    "- Containerized backend APIs with Docker and maintained Jenkins CI/CD build agents.",
                ],
            ),
            (
                "Projects",
                [
                    "Multi-Region Terraform Landing Zone: Authored reusable Terraform modules automating AWS VPC peering, EKS clusters, IAM roles, and centralized logging.",
                    "GitOps Delivery Platform: Implemented ArgoCD + GitHub Actions pipeline with automated rollbacks and Grafana SLO dashboards.",
                ],
            ),
            (
                "Education",
                [
                    "B.E. in Information Technology, Demo University, 2019",
                ],
            ),
            (
                "Certifications",
                [
                    "AWS Certified Solutions Architect - Associate (2022)",
                    "HashiCorp Certified: Terraform Associate (2023)",
                    "CKA: Certified Kubernetes Administrator (2024)",
                ],
            ),
        ],
    },
    {
        "filename": "alex_kumar_systems.pdf",
        "name": "Alex Kumar",
        "contact": "alex.kumar.demo@example.com | +1 555-0103 | Hyderabad, India",
        "sections": [
            (
                "Summary",
                [
                    "Linux Systems Administrator with 2 years of experience supporting on-premise and virtualized Linux servers, Docker deployments, and basic CI automation."
                ],
            ),
            (
                "Technical Skills",
                [
                    "Operating Systems: Linux (Ubuntu, CentOS, RHEL), Bash shell scripting",
                    "Containers & Tools: Docker, Git, Nginx, Networking (TCP/IP, DNS)",
                    "Cloud Exposure: Basic AWS S3 backups",
                ],
            ),
            (
                "Work Experience",
                [
                    "Systems Support Engineer | Meridian IT Services | 2024 - Present",
                    "- Administered 60+ Ubuntu and RHEL Linux servers, patching, DNS, and Nginx reverse proxies.",
                    "- Packaged internal Python tools into Docker containers and maintained Git repositories.",
                    "- Created Bash scripts for automated log rotation and AWS S3 archival backups.",
                ],
            ),
            (
                "Education",
                [
                    "B.Sc. in Computer Science, Sample State College, 2023",
                ],
            ),
        ],
    },
    {
        "filename": "priya_nair_aiml.pdf",
        "name": "Priya Nair",
        "contact": "priya.nair.demo@example.com | +1 555-0104 | Pune, India",
        "sections": [
            (
                "Summary",
                [
                    "AI / ML Engineer with 3 years of experience developing LLM applications, NLP extraction pipelines, FastAPI services, and Streamlit prototypes deployed with Docker."
                ],
            ),
            (
                "Technical Skills",
                [
                    "AI / NLP: Python, LLMs, Generative AI, RAG, Prompt Engineering, NLP, spaCy, Hugging Face, Transformers",
                    "ML & Data: PyTorch, Scikit-learn, Pandas, NumPy, SQL, PostgreSQL, MLflow",
                    "Engineering: FastAPI, REST APIs, Pydantic, Streamlit, Docker, GitHub Actions, CI/CD, GCP (Cloud Run, BigQuery)",
                ],
            ),
            (
                "Work Experience",
                [
                    "AI / ML Engineer | Lumina Data Labs | 2023 - Present",
                    "- Built production document processing and NLP extraction pipelines in Python using Hugging Face transformers and Pydantic structured outputs.",
                    "- Developed RAG-powered generative AI assistants with explainable citations and Streamlit recruiter review interfaces.",
                    "- Containerized FastAPI ML inference APIs with Docker and deployed to GCP Cloud Run via GitHub Actions CI/CD.",
                    "- Tracked model evaluation metrics and latency dashboards using MLflow.",
                    "Junior ML Developer | Crest Analytics | 2022 - 2023",
                    "- Trained PyTorch and Scikit-learn classification models on PostgreSQL/SQL datasets.",
                ],
            ),
            (
                "Projects",
                [
                    "Explainable Document Screening Prototype: Built a multi-PDF parser, LLM structured extraction workflow, and Streamlit dashboard with human-in-the-loop audit logs.",
                    "Customer Feedback NLP Pipeline: Automated topic extraction and sentiment trend reporting using spaCy, FastAPI, Docker, and BigQuery.",
                ],
            ),
            (
                "Education",
                [
                    "M.Tech in Artificial Intelligence, Demo Tech Institute, 2022",
                ],
            ),
            (
                "Certifications",
                [
                    "Google Cloud Certified - Professional Machine Learning Engineer (2024)",
                ],
            ),
        ],
    },
    {
        "filename": "rohan_mehta_data_analyst.pdf",
        "name": "Rohan Mehta",
        "contact": "rohan.mehta.demo@example.com | +1 555-0105 | Mumbai, India",
        "sections": [
            (
                "Summary",
                [
                    "Data Analyst focused on SQL reporting, Excel dashboards, and Python data cleaning for business stakeholders."
                ],
            ),
            (
                "Technical Skills",
                [
                    "Analytics: SQL, PostgreSQL, Python, Pandas, NumPy",
                    "BI Tools: Tableau, Power BI, Excel",
                ],
            ),
            (
                "Work Experience",
                [
                    "Data Analyst | ClearSight Retail | 2024 - Present",
                    "- Built weekly SQL and Tableau dashboards tracking inventory and sales metrics.",
                    "- Cleaned operational CSV datasets using Python and Pandas.",
                ],
            ),
            (
                "Education",
                [
                    "B.Com (Analytics), Sample City University, 2023",
                ],
            ),
        ],
    },
]


def _write_resume_pdf(spec: Dict[str, object], output_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "CandidateName",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=4,
    )
    contact_style = ParagraphStyle(
        "Contact",
        parent=styles["Normal"],
        fontSize=9,
        textColor="#475569",
        spaceAfter=10,
    )
    header_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11,
        spaceBefore=8,
        spaceAfter=4,
        textColor="#0f172a",
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        spaceAfter=3,
    )

    story = [
        Paragraph(str(spec["name"]), name_style),
        Paragraph(str(spec["contact"]), contact_style),
    ]
    for section_title, bullets in spec["sections"]:
        story.append(Paragraph(str(section_title).upper(), header_style))
        for b in bullets:
            story.append(Paragraph(str(b), body_style))
        story.append(Spacer(1, 3))

    doc.build(story)


def generate_all() -> None:
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    JDS_DIR.mkdir(parents=True, exist_ok=True)

    for fname, content in JOB_DESCRIPTIONS.items():
        (JDS_DIR / fname).write_text(content, encoding="utf-8")

    for spec in SYNTHETIC_RESUMES:
        out_file = RESUMES_DIR / str(spec["filename"])
        _write_resume_pdf(spec, out_file)

    print(
        f"Generated {len(SYNTHETIC_RESUMES)} sample PDF resumes in {RESUMES_DIR} "
        f"and {len(JOB_DESCRIPTIONS)} JDs in {JDS_DIR}."
    )


if __name__ == "__main__":
    generate_all()
