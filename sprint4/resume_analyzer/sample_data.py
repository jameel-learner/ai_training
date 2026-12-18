"""Synthetic resumes and job descriptions from the Resume Analyzer notebook."""

from __future__ import annotations

import io
import textwrap

RESUMES: dict[str, str] = {
    "asha_menon.pdf": """
ASHA MENON
asha.menon@example.com | +91 98450 11223 | Bengaluru

SUMMARY
Backend engineer, 4 years. Python and Django. Built and owned billing services.

EXPERIENCE
Senior Software Engineer, Finlytics (2023-present)
- Rebuilt the invoicing service in Django REST Framework; cut p95 latency 820ms to 210ms
- Introduced Celery + Redis for async reconciliation jobs, 40k jobs/day
- Mentored 2 juniors through their first production deploys

Software Engineer, Kaveri Systems (2021-2023)
- Postgres schema design and query tuning for a multi-tenant SaaS
- Wrote the CI pipeline in GitHub Actions, cut build time 18min to 6min

SKILLS
Python, Django, DRF, Celery, PostgreSQL, Redis, Docker, GitHub Actions, pytest

EDUCATION
B.E. Computer Science, RV College of Engineering, 2021
""",
    "rahul_desai.pdf": """
RAHUL DESAI
rahul.desai@example.com | +91 99001 44556 | Pune

SUMMARY
ML engineer, 3 years. NLP and retrieval systems. Shipped two RAG products.

EXPERIENCE
ML Engineer, Vaktra AI (2022-present)
- Built a RAG assistant over 200k support tickets; deflection rate 31%
- Owned the eval harness: 400 golden questions, nightly regression runs
- Migrated embeddings from OpenAI to a self-hosted bge-large, 70% cost reduction

Data Scientist, Trilok Analytics (2021-2022)
- Churn models in scikit-learn and XGBoost for a telco client

SKILLS
Python, PyTorch, LangChain, FAISS, pgvector, FastAPI, scikit-learn, XGBoost, MLflow

EDUCATION
M.Tech Data Science, IIT Hyderabad, 2021
""",
    "fatima_qureshi.pdf": """
FATIMA QURESHI
fatima.q@example.com | +91 90080 77889 | Hyderabad

SUMMARY
Full-stack developer, 6 years. React front ends on Node and Python back ends.

EXPERIENCE
Lead Engineer, Nimbus Retail (2021-present)
- Led a 5-person team rebuilding the storefront in React and TypeScript
- Cut Largest Contentful Paint from 4.1s to 1.3s via code splitting and SSR
- Designed the GraphQL layer over 6 legacy REST services

Full Stack Developer, Sahara Tech (2019-2021)
- Node/Express APIs, MongoDB, and a React admin console

SKILLS
JavaScript, TypeScript, React, Next.js, Node.js, GraphQL, MongoDB, Python, AWS

EDUCATION
B.Tech Information Technology, Osmania University, 2019
""",
    "vikram_iyer.pdf": """
VIKRAM IYER
vikram.iyer@example.com | +91 88670 33445 | Chennai

SUMMARY
Platform and DevOps engineer, 7 years. Kubernetes, Terraform, and cost control.

EXPERIENCE
Staff Platform Engineer, Orbit Health (2020-present)
- Migrated 60 services from EC2 to EKS with zero customer-visible downtime
- Terraform modules adopted by 8 teams; environment spin-up 3 days to 40 minutes
- Cut monthly AWS spend 34% through rightsizing and spot instance scheduling

DevOps Engineer, Marina Cloud (2018-2020)
- Jenkins to GitLab CI migration, Prometheus and Grafana observability stack

SKILLS
Kubernetes, Terraform, AWS, Docker, Go, Python, Prometheus, Grafana, ArgoCD

EDUCATION
B.E. Electronics, Anna University, 2018
""",
    "neha_gupta.pdf": """
NEHA GUPTA
neha.gupta@example.com | +91 97110 22334 | Delhi

SUMMARY
Recent graduate, 1 year. Python, data pipelines, and an internship in applied AI.

EXPERIENCE
Junior Data Engineer, Sankalp Data (2024-present)
- Airflow DAGs ingesting 12 vendor feeds into Snowflake
- Wrote dbt models and data-quality tests for the finance mart

AI Intern, Vidya Labs (Summer 2023)
- Prototyped a document Q&A bot with LangChain and Chroma
- Fine-tuned a DistilBERT classifier for ticket routing, 0.87 F1

SKILLS
Python, SQL, Airflow, dbt, Snowflake, pandas, LangChain, Chroma, Git

EDUCATION
B.Sc. Computer Science, Delhi University, 2024
""",
}

JOB_DESCRIPTIONS: list[dict[str, str]] = [
    {
        "id": "JD-101",
        "company": "Perch Payments",
        "title": "Senior Backend Engineer (Python)",
        "text": "Own our payments and invoicing services. Django or FastAPI in production, strong PostgreSQL, "
        "async task queues (Celery/RQ), 4+ years. You will lead the re-architecture of billing and mentor "
        "two engineers. Bengaluru, hybrid.",
    },
    {
        "id": "JD-102",
        "company": "Kalpana AI",
        "title": "AI Engineer - RAG & Retrieval",
        "text": "Build retrieval-augmented systems over large private corpora. Wanted: embeddings, vector "
        "databases, chunking strategy, and above all rigorous evaluation. Experience owning an eval harness "
        "is the top signal for us. 2+ years. Remote, India.",
    },
    {
        "id": "JD-103",
        "company": "Vault Commerce",
        "title": "Lead Full-Stack Engineer",
        "text": "React/TypeScript front end over Node and GraphQL services. You will lead a small team, own "
        "front-end performance budgets, and drive the migration off our legacy REST layer. 5+ years, "
        "team-lead experience required. Hyderabad.",
    },
    {
        "id": "JD-104",
        "company": "Steady State",
        "title": "Platform Engineer (Kubernetes)",
        "text": "Run our EKS estate and Terraform module library. We care about migration experience, cost "
        "optimisation, and self-service developer tooling. Go or Python. 5+ years. Chennai or remote.",
    },
    {
        "id": "JD-105",
        "company": "Bright Ledger",
        "title": "Junior Data Engineer",
        "text": "Airflow, dbt, and a Snowflake warehouse. Ideal for 0-2 years experience. You will own vendor "
        "feed ingestion and data-quality testing. Mentorship provided. Delhi NCR.",
    },
    {
        "id": "JD-106",
        "company": "Northwind Robotics",
        "title": "Principal Embedded Engineer",
        "text": "C++ on ARM microcontrollers, RTOS, motor control, and hardware bring-up. 12+ years in embedded "
        "systems. Deep signal-processing background essential. Pune.",
    },
]


def render_pdf(body: str) -> bytes:
    """Render plain text into a genuine PDF (so PyPDFLoader does real parsing)."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    _, height = LETTER
    y = height - 60
    for raw_line in body.strip().split("\n"):
        for line in textwrap.wrap(raw_line, 95) or [""]:
            if y < 60:
                c.showPage()
                y = height - 60
            c.setFont("Helvetica", 9.5)
            c.drawString(55, y, line)
            y -= 13
    c.save()
    return buf.getvalue()
