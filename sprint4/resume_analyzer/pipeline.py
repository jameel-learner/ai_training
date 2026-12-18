"""Resume analyzer pipeline - the LangChain + LangGraph logic from the notebook,
without any Streamlit code so it can be reused or tested on its own.

Stages:
    1. PDF -> text                       (PyPDFLoader)
    2. text -> Candidate                 (with_structured_output + .batch)
    3. TF-IDF prefilter                  (retrieve ...)
    4. LLM fit scoring                   (... then rerank)
    5. Tailored resume + guardrail audit
    6. Application email, human review   (LangGraph checkpointer + interrupt_before)
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, TypedDict

from pydantic import BaseModel, Field

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------------------
# Schemas - field descriptions are sent to the model as part of the tool schema
# ---------------------------------------------------------------------------
class Candidate(BaseModel):
    """A structured candidate profile."""

    name: str = Field(description="Full name as written on the resume")
    email: str = Field(description="Primary email address")
    location: str = Field(default="", description="City, if stated")
    years_experience: float = Field(description="Total professional years; estimate from dates if not stated")
    current_title: str = Field(default="", description="Most recent job title")
    skills: list[str] = Field(description="Technologies and tools explicitly mentioned")
    achievements: list[str] = Field(description="Each bullet as 'what they did + measurable impact'")
    education: list[str] = Field(description="Degree, institution, year")


class Fit(BaseModel):
    score: int = Field(ge=0, le=100, description="Overall fit, 0-100")
    matched_skills: list[str] = Field(description="Candidate skills the JD explicitly asks for")
    gaps: list[str] = Field(description="JD requirements the candidate does not evidence")
    rationale: str = Field(description="Two sentences maximum, concrete and specific")


class TailoredResume(BaseModel):
    headline: str = Field(description="One line positioning the candidate for THIS role")
    summary: str = Field(description="3 sentences, mirroring the role's language")
    highlighted_skills: list[str] = Field(description="Reordered so the role's requirements lead")
    reordered_achievements: list[str] = Field(description="Most role-relevant first; rephrased but factually unchanged")
    addressing_gaps: str = Field(description="Honest one-liner on the main gap and any adjacent evidence")


class Application(BaseModel):
    to: str = Field(description="Recipient - use careers@<company-slug>.com")
    subject: str = Field(description="Specific and role-referencing; no generic openers")
    body: str = Field(description="150-200 words, plain text, no markdown, signed with the candidate's name")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_llm(model: str, api_key: str):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=OPENROUTER_BASE,
        api_key=api_key,
        temperature=0,  # extraction and scoring want determinism, not flair
        timeout=60,
        max_retries=3,
        streaming=True,  # tokens stream as generated; batch/structured calls still return whole objects
    )


# ---------------------------------------------------------------------------
# 1-2. Load + extract
# ---------------------------------------------------------------------------
def pdf_to_text(name: str, data: bytes) -> str:
    from langchain_community.document_loaders import PyPDFLoader

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, name)
        Path(path).write_bytes(data)
        pages = PyPDFLoader(path).load()
    return "\n".join(p.page_content for p in pages)


def extract_profiles(llm, texts: list[str], max_concurrency: int = 5) -> list[Candidate]:
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You extract structured data from resumes. Record ONLY what the document states. "
                "Never infer or embellish. If a field is genuinely absent, use an empty value.",
            ),
            ("human", "Resume text:\n\n{resume_text}"),
        ]
    )
    extractor = prompt | llm.with_structured_output(Candidate)
    return extractor.batch([{"resume_text": t} for t in texts], config={"max_concurrency": max_concurrency})


# ---------------------------------------------------------------------------
# 3. Cheap lexical prefilter
# ---------------------------------------------------------------------------
def prefilter(profiles: list[Candidate], jds: list[dict], k: int):
    """Return (similarity matrix [candidates x jds], shortlists {name: [jd, ...]})."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    jd_texts = [f"{jd['title']} {jd['text']}" for jd in jds]
    profile_texts = [f"{p.current_title} {' '.join(p.skills)} {' '.join(p.achievements)}" for p in profiles]
    vec = TfidfVectorizer(stop_words="english").fit(jd_texts + profile_texts)
    sim = cosine_similarity(vec.transform(profile_texts), vec.transform(jd_texts))
    shortlists = {p.name: [jds[j] for j in sim[i].argsort()[::-1][:k]] for i, p in enumerate(profiles)}
    return sim, shortlists


# ---------------------------------------------------------------------------
# 4. LLM fit scoring
# ---------------------------------------------------------------------------
def score_candidates(llm, profiles: list[Candidate], shortlists: dict[str, list[dict]], max_concurrency: int = 8):
    """Return {name: [(jd, Fit), ...]} sorted best first."""
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a rigorous technical recruiter. Score the candidate against the role. "
                "Weight demonstrated impact over keyword presence. Be honest about seniority mismatches "
                "in BOTH directions - under-qualified and over-qualified are both poor fits.",
            ),
            ("human", "CANDIDATE PROFILE:\n{profile}\n\nROLE: {title} at {company}\n{jd_text}"),
        ]
    )
    scorer = prompt | llm.with_structured_output(Fit)
    pairs, meta = [], []
    for p in profiles:
        for jd in shortlists[p.name]:
            pairs.append(
                {
                    "profile": json.dumps(p.model_dump(), indent=2),
                    "title": jd["title"],
                    "company": jd["company"],
                    "jd_text": jd["text"],
                }
            )
            meta.append((p, jd))
    fits = scorer.batch(pairs, config={"max_concurrency": max_concurrency})
    results: dict[str, list[tuple[dict, Fit]]] = {p.name: [] for p in profiles}
    for (p, jd), fit in zip(meta, fits):
        results[p.name].append((jd, fit))
    for name in results:
        results[name].sort(key=lambda x: -x[1].score)
    return results


# ---------------------------------------------------------------------------
# 5. Tailoring + guardrail
# ---------------------------------------------------------------------------
def tailor_resumes(llm, profiles: list[Candidate], results, top_n: int, min_score: int = 0, max_concurrency: int = 8):
    """Return [(candidate, jd, fit, TailoredResume), ...] for each candidate's top N roles."""
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You tailor an existing resume to one specific role.\n"
                "HARD RULE: you may reorder, reweight, and rephrase, but you may NOT introduce any skill, "
                "employer, technology, or achievement absent from the source profile. Inventing a "
                "qualification is a disqualifying failure.\n"
                "Mirror the role's own vocabulary where the candidate's real experience supports it.",
            ),
            (
                "human",
                "SOURCE PROFILE:\n{profile}\n\nTARGET ROLE: {title} at {company}\n{jd_text}\n\n"
                "FIT ANALYSIS - matched: {matched}\nFIT ANALYSIS - gaps: {gaps}",
            ),
        ]
    )
    tailor = prompt | llm.with_structured_output(TailoredResume)
    inputs, meta = [], []
    for p in profiles:
        for jd, fit in results[p.name][:top_n]:
            if fit.score < min_score:
                continue
            inputs.append(
                {
                    "profile": json.dumps(p.model_dump(), indent=2),
                    "title": jd["title"],
                    "company": jd["company"],
                    "jd_text": jd["text"],
                    "matched": ", ".join(fit.matched_skills),
                    "gaps": ", ".join(fit.gaps) or "none identified",
                }
            )
            meta.append((p, jd, fit))
    if not inputs:
        return []
    tailored = tailor.batch(inputs, config={"max_concurrency": max_concurrency})
    return [(p, jd, fit, tr) for (p, jd, fit), tr in zip(meta, tailored)]


def audit_skills(profile: Candidate, tr: TailoredResume) -> list[str]:
    """Skills claimed in the tailored resume with no basis in the source profile.
    Exact substring match - deliberately strict ('DRF' vs 'Django REST Framework' will flag)."""
    source = " ".join(profile.skills + profile.achievements + [profile.current_title]).lower()
    return [s for s in tr.highlighted_skills if s.lower() not in source]


# ---------------------------------------------------------------------------
# 6. Application email + LangGraph human-in-the-loop
# ---------------------------------------------------------------------------
def make_drafter(llm):
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You write application emails in the candidate's own voice.\n"
                "Rules: lead with the single strongest evidence of fit. Cite one concrete, quantified "
                "achievement. No flattery, no cliches ('I am writing to express my keen interest'), "
                "no invented facts. 150-200 words.",
            ),
            (
                "human",
                "CANDIDATE: {name} <{email}>\nROLE: {title} at {company}\n\n"
                "TAILORED POSITIONING:\n{tailored}\n\n"
                "(An optional reviewer note follows; if non-empty, revise accordingly.)\n"
                "REVIEWER NOTE: {feedback}",
            ),
        ]
    )
    from langchain_core.utils.function_calling import convert_to_openai_tool

    # A dict (JSON) schema instead of the Pydantic class makes .stream() yield growing
    # partial dicts - {"to": ..}, {"to": .., "subject": ..}, {.., "body": "Dear ..."} -
    # so the email can be shown while it is written. We validate with Pydantic at the end.
    drafter = prompt | llm.with_structured_output(convert_to_openai_tool(Application), method="function_calling")

    def make_draft(
        p: Candidate, jd: dict, tr: TailoredResume, feedback: str = "", on_partial: Callable[[dict], None] | None = None
    ) -> Application:
        last: dict = {}
        for partial in drafter.stream(
            {
                "name": p.name,
                "email": p.email,
                "title": jd["title"],
                "company": jd["company"],
                "tailored": json.dumps(tr.model_dump(), indent=2),
                "feedback": feedback or "(none)",
            }
        ):
            if partial:
                last = partial
                if on_partial is not None:
                    on_partial(partial)
        return Application(**last)

    return make_draft


def create_mock_gmail_draft(app: Application, drafts_dir: Path) -> tuple[str, Path]:
    """MOCK Gmail: writes an .eml file. Never sends anything.
    The real version would use the gmail.compose scope, which can create drafts but cannot send."""
    drafts_dir.mkdir(parents=True, exist_ok=True)
    draft_id = f"mock-{uuid.uuid4().hex[:8]}"
    msg = EmailMessage()
    msg["To"], msg["Subject"] = app.to, app.subject
    msg.set_content(app.body)
    path = drafts_dir / f"{draft_id}.eml"
    path.write_bytes(bytes(msg))
    return draft_id, path


class AppState(TypedDict, total=False):
    candidate: dict
    jd: dict
    tailored: dict
    application: dict
    feedback: str
    approved: bool
    revisions: int
    draft_id: str
    draft_path: str


MAX_REVISIONS = 3


def build_graph(llm, drafts_dir: Path):
    """draft -> [PAUSE] review -> gmail -> END, with a revise loop review -> draft.

    The notebook routed straight from "draft" with interrupt_before=["gmail"]; because
    approved=False on the first pass, that router sent the run back to "draft" until the
    revision limit and never paused. An explicit no-op "review" node, interrupted before,
    gives the human gate a fixed place: the run always stops after each draft.
    """
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.config import get_stream_writer
    from langgraph.graph import END, START, StateGraph

    make_draft = make_drafter(llm)

    def node_draft(state: AppState) -> dict[str, Any]:
        app = make_draft(
            Candidate(**state["candidate"]),
            state["jd"],
            TailoredResume(**state["tailored"]),
            state.get("feedback", ""),
            # Partial drafts go out on the "custom" stream: graph.stream(..., stream_mode="custom").
            # With graph.invoke() the writer is a no-op.
            on_partial=get_stream_writer(),
        )
        return {"application": app.model_dump(), "revisions": state.get("revisions", 0) + 1}

    def node_gmail(state: AppState) -> dict[str, Any]:
        draft_id, path = create_mock_gmail_draft(Application(**state["application"]), drafts_dir)
        return {"draft_id": draft_id, "draft_path": str(path)}

    def route_after_review(state: AppState) -> str:
        if state.get("approved"):
            return "gmail"
        if state.get("revisions", 0) >= MAX_REVISIONS:
            return END
        return "draft"

    def node_review(state: AppState) -> dict[str, Any]:
        return {}  # the human acts while the graph is paused before this node

    g = StateGraph(AppState)
    g.add_node("draft", node_draft)
    g.add_node("review", node_review)
    g.add_node("gmail", node_gmail)
    g.add_edge(START, "draft")
    g.add_edge("draft", "review")
    g.add_conditional_edges("review", route_after_review, {"gmail": "gmail", "draft": "draft", END: END})
    g.add_edge("gmail", END)
    # The checkpointer persists state while paused; resume with graph.invoke(None, config).
    return g.compile(checkpointer=MemorySaver(), interrupt_before=["review"])
