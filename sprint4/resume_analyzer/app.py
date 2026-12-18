"""Resume analyzer - LangChain + LangGraph walkthrough as a Streamlit app.

Streamlit version of the notebook "Resume_analyzer_langchain.ipynb":

    resumes (PDF) -> structured profiles -> TF-IDF prefilter -> LLM fit scores
    -> tailored resumes + guardrail audit -> application email with human review
    (LangGraph checkpointer + interrupt) -> mock Gmail draft (.eml, never sent)

Run from the repo root:
    .venv\\Scripts\\streamlit.exe run sprint4\\resume_analyzer\\app.py
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
for _env in (_HERE.parent / ".env", _HERE.parent.parent / ".env", _HERE.parent.parent / "sprint5" / ".env"):
    load_dotenv(_env, override=False)

import pipeline as pl  # noqa: E402
from sample_data import JOB_DESCRIPTIONS, RESUMES, render_pdf  # noqa: E402

DRAFTS_DIR = _HERE / "drafts"
MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku", "google/gemini-2.0-flash-001", "openai/gpt-4o"]

st.set_page_config(page_title="Resume analyzer", page_icon=":material/badge:", layout="wide")

# ---------------------------------------------------------------------------
# Session state (one place)
# ---------------------------------------------------------------------------
STAGE_KEYS = ["raw", "profiles", "sim", "shortlists", "results", "tailored"]
for _k in STAGE_KEYS:
    st.session_state.setdefault(_k, None)
st.session_state.setdefault("session_id", uuid.uuid4().hex[:8])
st.session_state.setdefault("threads", {})  # label -> thread config
st.session_state.setdefault("jd_df", pd.DataFrame(JOB_DESCRIPTIONS))


def reset_from(stage: str) -> None:
    """Clear a stage and everything downstream of it."""
    for k in STAGE_KEYS[STAGE_KEYS.index(stage) :]:
        st.session_state[k] = None
    st.session_state.threads = {}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenRouter API key", value=os.getenv("OPENROUTER_API_KEY", ""), type="password")
    model = st.selectbox(
        "Model",
        MODELS,
        accept_new_options=True,
        help="Must support tool calling - with_structured_output() depends on it.",
    )
    st.divider()
    st.subheader("Progress")
    for label, key in [
        ("Profiles extracted", "profiles"),
        ("Candidates scored", "results"),
        ("Resumes tailored", "tailored"),
    ]:
        done = st.session_state[key] is not None
        st.markdown(f"{':material/check_circle:' if done else ':material/radio_button_unchecked:'} {label}")
    if st.button("Start over", icon=":material/restart_alt:", width="stretch"):
        reset_from("raw")
        st.rerun()


@st.cache_resource(show_spinner=False)
def get_llm(model: str, api_key: str):
    return pl.make_llm(model, api_key)


@st.cache_resource(show_spinner=False)
def get_graph(model: str, api_key: str):
    """One compiled graph (and its MemorySaver) per model, kept across reruns so paused runs survive."""
    return pl.build_graph(get_llm(model, api_key), DRAFTS_DIR)


@st.cache_data(show_spinner=False)
def sample_pdfs() -> dict[str, bytes]:
    return {name: render_pdf(body) for name, body in RESUMES.items()}


st.title(":material/badge: Resume analyzer")
st.caption("A LangChain + LangGraph pipeline: extract, match, tailor, and draft applications - with a human in the loop.")

if not api_key:
    st.warning("Add your OpenRouter API key in the sidebar (or in `sprint4/.env`) to start.")
    st.stop()

llm = get_llm(model, api_key)

overview_tab, resumes_tab, jobs_tab, match_tab, tailor_tab, apply_tab = st.tabs(
    [
        ":material/schema: Overview",
        ":material/description: 1 - Resumes",
        ":material/work: 2 - Jobs",
        ":material/compare_arrows: 3 - Match",
        ":material/edit_note: 4 - Tailor",
        ":material/mail: 5 - Apply",
    ]
)

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with overview_tab:
    st.mermaid_chart(
        """
graph TD
    A[Resume PDFs] -->|PyPDFLoader| B(Raw text)
    B -->|with_structured_output| C[Validated candidate profiles]
    D[Job descriptions] --> E[TF-IDF + cosine similarity]
    C --> E
    E -->|Stage 1: cheap lexical filter| F[Shortlisted roles]
    F -->|Stage 2: LLM fit scoring| G[Fit scores, matches and gaps]
    G --> H[Tailored resume generator]
    H --> I{Guardrail audit}
    I -->|Flagged| J[Needs human review]
    I -->|Passed| K[Application email]
    subgraph LangGraph state machine
        K --> L[draft]
        L --> M{Human review - paused}
        M -->|Approve| N[gmail]
        M -->|Reject + feedback| L
    end
    N --> P[Mock Gmail draft - never sent]
""",
        alt="Pipeline from resume PDFs to a reviewed Gmail draft",
    )
    st.table(
        pd.DataFrame(
            [
                ("Model returns prose when you need JSON", "with_structured_output(PydanticModel)", "1"),
                ("50 resumes x 6 JDs sequentially is slow", ".batch() with max_concurrency", "1, 3, 4"),
                ("Too many JDs to send them all to the LLM", "retrieve-then-rerank", "3"),
                ("Model invents experience", "deterministic guardrail audit", "4"),
                ("Workflow must pause for a human", "LangGraph checkpointer + interrupt", "5"),
            ],
            columns=["Problem without a framework", "LangChain concept", "Tab"],
        ),
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# 1. Resumes -> profiles
# ---------------------------------------------------------------------------
with resumes_tab:
    st.subheader("Load resumes and extract structured profiles")
    c1, c2 = st.columns([1, 2])
    with c1:
        use_samples = st.toggle("Include the 5 sample resumes", value=True)
    with c2:
        uploads = st.file_uploader("Add your own resume PDFs", type=["pdf"], accept_multiple_files=True)

    sources: dict[str, bytes] = dict(sample_pdfs()) if use_samples else {}
    for f in uploads or []:
        sources[f.name] = f.getvalue()
    st.caption(f"{len(sources)} resume(s) ready: {', '.join(sorted(sources)) or 'none'}")

    if st.button("Extract profiles", type="primary", icon=":material/auto_awesome:", disabled=not sources):
        reset_from("raw")
        with st.status("Extracting profiles...", expanded=True) as s:
            st.write("Parsing PDFs with `PyPDFLoader`...")
            raw = [{"name": n, "text": pl.pdf_to_text(n, d)} for n, d in sorted(sources.items())]
            st.write(f"Calling `extractor.batch()` on {len(raw)} resumes concurrently...")
            try:
                profiles = pl.extract_profiles(llm, [r["text"] for r in raw])
            except Exception as e:
                s.update(label="Extraction failed", state="error")
                st.error(str(e))
                st.stop()
            st.session_state.raw, st.session_state.profiles = raw, profiles
            s.update(label=f"Extracted {len(profiles)} profiles", state="complete", expanded=False)

    profiles = st.session_state.profiles
    if profiles:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Name": p.name,
                        "Title": p.current_title,
                        "Years": p.years_experience,
                        "Location": p.location,
                        "Skills": len(p.skills),
                        "Email": p.email,
                    }
                    for p in profiles
                ]
            ),
            hide_index=True,
            column_config={"Years": st.column_config.NumberColumn(format="%.1f")},
            alt="Extracted candidate profiles",
        )
        pick = st.selectbox("Inspect a profile", [p.name for p in profiles])
        idx = [p.name for p in profiles].index(pick)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Validated `Candidate` object**")
            st.json(profiles[idx].model_dump())
        with c2:
            st.markdown("**Raw PDF text**")
            st.code(st.session_state.raw[idx]["text"], language=None, wrap_lines=True)

# ---------------------------------------------------------------------------
# 2. Job descriptions
# ---------------------------------------------------------------------------
with jobs_tab:
    st.subheader("Job descriptions")
    st.caption("Edit, add, or delete roles. Changes apply the next time you run matching.")
    jd_edit = st.data_editor(
        st.session_state.jd_df,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "id": st.column_config.TextColumn("ID", width="small", required=True),
            "company": st.column_config.TextColumn("Company", required=True),
            "title": st.column_config.TextColumn("Title", required=True),
            "text": st.column_config.TextColumn("Description", width="large", required=True),
        },
        key="jd_editor",
        alt="Editable job descriptions",
    )
    jds = [
        {k: str(row[k]) for k in ("id", "company", "title", "text")}
        for _, row in jd_edit.dropna(subset=["id", "title", "text"]).iterrows()
    ]
    st.caption(f"{len(jds)} job descriptions")

# ---------------------------------------------------------------------------
# 3. Match: retrieve then rerank
# ---------------------------------------------------------------------------
with match_tab:
    st.subheader("Retrieve, then rerank")
    if not profiles:
        st.info("Extract profiles in tab 1 first.", icon=":material/arrow_back:")
    elif not jds:
        st.info("Add at least one job description in tab 2.", icon=":material/arrow_back:")
    else:
        st.markdown(
            "**Stage 1** - TF-IDF cosine similarity shortlists the top *K* roles per candidate (no API calls). "
            "**Stage 2** - the LLM scores only the shortlisted pairs against a validated `Fit` schema (0-100)."
        )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            k = st.slider("Shortlist size K", 1, len(jds), min(4, len(jds)), width=300)
            run_match = st.button("Run matching", type="primary", icon=":material/play_arrow:")
        if run_match:
            reset_from("sim")
            sim, shortlists = pl.prefilter(profiles, jds, k)
            st.session_state.sim, st.session_state.shortlists = sim, shortlists
            n_pairs = sum(len(v) for v in shortlists.values())
            with st.spinner(f"Scoring {n_pairs} candidate-role pairs concurrently..."):
                try:
                    st.session_state.results = pl.score_candidates(llm, profiles, shortlists)
                except Exception as e:
                    st.error(f"Scoring failed: {e}")

        if st.session_state.sim is not None:
            sim, shortlists = st.session_state.sim, st.session_state.shortlists
            n_jds = sim.shape[1]
            avoided = len(profiles) * n_jds - sum(len(v) for v in shortlists.values())
            m1, m2, m3 = st.columns(3)
            m1.metric("Candidate-role pairs", len(profiles) * n_jds, border=True)
            m2.metric("Sent to the LLM", len(profiles) * n_jds - avoided, border=True)
            m3.metric("LLM calls avoided", avoided, border=True)

            with st.expander("Stage 1 - TF-IDF similarity matrix", icon=":material/grid_on:"):
                jd_ids = [jd["id"] for jd in jds][:n_jds]
                st.dataframe(
                    pd.DataFrame(sim, index=[p.name for p in profiles], columns=jd_ids).style.background_gradient(
                        cmap="Blues", axis=None
                    ).format("{:.2f}"),
                    alt="TF-IDF cosine similarity between candidates and job descriptions",
                )

        results = st.session_state.results
        if results:
            st.markdown("**Stage 2 - LLM fit scores**")
            rows = [
                {
                    "Candidate": name,
                    "Role": f"{jd['id']} - {jd['title']}",
                    "Company": jd["company"],
                    "Score": fit.score,
                    "Matched": fit.matched_skills,
                    "Gaps": fit.gaps,
                    "Rationale": fit.rationale,
                }
                for name, pairs in results.items()
                for jd, fit in pairs
            ]
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                column_config={
                    "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                    "Matched": st.column_config.ListColumn(),
                    "Gaps": st.column_config.ListColumn(),
                    "Rationale": st.column_config.TextColumn(width="large"),
                },
                alt="LLM fit scores for each shortlisted candidate-role pair",
            )

# ---------------------------------------------------------------------------
# 4. Tailored resumes + guardrail
# ---------------------------------------------------------------------------
with tailor_tab:
    st.subheader("Tailored resumes and the hallucination guardrail")
    results = st.session_state.results
    if not results:
        st.info("Run matching in tab 3 first.", icon=":material/arrow_back:")
    else:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            top_n = st.number_input("Top N roles per candidate", 1, 5, 2, width=200)
            min_score = st.slider(
                "Minimum fit score", 0, 100, 0, width=300, help="Candidates below this never reach tailoring."
            )
            run_tailor = st.button("Generate tailored resumes", type="primary", icon=":material/play_arrow:")
        if run_tailor:
            reset_from("tailored")
            with st.spinner("Tailoring resumes concurrently..."):
                try:
                    st.session_state.tailored = pl.tailor_resumes(llm, profiles, results, int(top_n), min_score)
                except Exception as e:
                    st.error(f"Tailoring failed: {e}")

        tailored = st.session_state.tailored
        if tailored is not None:
            if not tailored:
                st.warning("No candidate-role pairs met the minimum score.")
            audits = [pl.audit_skills(p, tr) for p, _, _, tr in tailored]
            if tailored:
                passed = sum(1 for a in audits if not a)
                st.metric("Passed the guardrail audit", f"{passed}/{len(tailored)}", border=True, width=260)
                st.caption(
                    "Exact string matching is deliberately strict - 'DRF' vs 'Django REST Framework' will flag. "
                    "Where should fuzzy matching stop and human review begin?"
                )
            for (p, jd, fit, tr), unsupported in zip(tailored, audits):
                icon = ":material/flag:" if unsupported else ":material/verified:"
                with st.expander(f"{p.name} -> {jd['title']} at {jd['company']} (fit {fit.score})", icon=icon):
                    if unsupported:
                        st.warning(", ".join(unsupported), title="Unsupported skills - flag for review")
                    else:
                        st.success("Every highlighted skill appears in the source profile.", title="Audit passed")
                    st.markdown(f"### {tr.headline}")
                    st.markdown(tr.summary)
                    st.markdown("**Skills:** " + ", ".join(tr.highlighted_skills))
                    st.markdown("**Achievements**\n" + "\n".join(f"- {a}" for a in tr.reordered_achievements))
                    st.caption(f"Gap note: {tr.addressing_gaps}")

# ---------------------------------------------------------------------------
# 5. Application email with human-in-the-loop (LangGraph)
# ---------------------------------------------------------------------------
with apply_tab:
    st.subheader("Draft, review, approve")
    tailored = st.session_state.tailored
    if not tailored:
        st.info("Generate tailored resumes in tab 4 first.", icon=":material/arrow_back:")
    else:
        graph = get_graph(model, api_key)
        labels = {f"{p.name} -> {jd['title']} at {jd['company']} (fit {fit.score})": i for i, (p, jd, fit, _) in enumerate(tailored)}

        def thread_config(label: str) -> dict:
            p, jd, _, _ = tailored[labels[label]]
            tid = f"{st.session_state.session_id}|{model}|{p.name}|{jd['id']}"
            return {"configurable": {"thread_id": tid}}

        def stream_graph(inp: dict | None, cfg: dict) -> None:
            """Run (or resume) the graph, showing the email as the draft node writes it."""
            slot = st.empty()
            for part in graph.stream(inp, cfg, stream_mode="custom"):
                with slot.container(border=True):
                    st.markdown(f"**To:** {part.get('to', '')}  \n**Subject:** {part.get('subject', '')}")
                    st.divider()
                    st.text(part.get("body", "") + " ▌")

        def start_run(label: str, stream: bool = False) -> None:
            p, jd, _, tr = tailored[labels[label]]
            cfg = thread_config(label)
            inputs = {
                "candidate": p.model_dump(),
                "jd": jd,
                "tailored": tr.model_dump(),
                "approved": False,
                "revisions": 0,
                "feedback": "",
            }
            if stream:
                stream_graph(inputs, cfg)
            else:
                graph.invoke(inputs, cfg)
            st.session_state.threads[label] = cfg

        with st.container(horizontal=True, vertical_alignment="bottom"):
            label = st.selectbox("Candidate and role", list(labels), width=520)
            if st.button("Draft all top roles", icon=":material/stacks:", help="Start a paused review thread for each candidate's best role."):
                seen: set[str] = set()
                with st.spinner("Drafting..."):
                    for lbl, i in labels.items():
                        name = tailored[i][0].name
                        if name not in seen and lbl not in st.session_state.threads:
                            start_run(lbl)
                        seen.add(name)

        cfg = st.session_state.threads.get(label)
        snap = graph.get_state(cfg) if cfg else None

        if snap is None or not snap.values:
            st.markdown(
                "Starting a run executes the `draft` node and then **pauses** before `review`. "
                "Nothing reaches the mailbox until you approve."
            )
            if st.button("Draft application email", type="primary", icon=":material/edit:"):
                start_run(label, stream=True)
                st.rerun()
        else:
            values = snap.values
            app = pl.Application(**values["application"])
            paused = snap.next == ("review",)
            if paused:
                st.info(
                    f"Paused for human review - revision {values['revisions']} of {pl.MAX_REVISIONS}. "
                    f"Next node: `{snap.next[0]}` (queued, not executed).",
                    icon=":material/pause_circle:",
                )
            elif values.get("draft_id"):
                st.success(
                    f"Draft `{values['draft_id']}` saved after {values['revisions']} revision(s). Nothing was sent.",
                    title="Approved",
                )
            else:
                st.warning("Revision limit reached - the run stopped without a draft.", title="Stopped")

            with st.container(border=True):
                st.markdown(f"**To:** {app.to}  \n**Subject:** {app.subject}")
                st.divider()
                st.text(app.body)
                st.caption(f"{len(app.body.split())} words")

            if paused:
                feedback = st.text_area(
                    "Reviewer feedback",
                    placeholder="e.g. Too formal and too long. Cut to under 130 words and open with the hardest number.",
                    key=f"fb_{label}",
                )
                with st.container(horizontal=True):
                    if st.button(
                        "Reject and revise",
                        icon=":material/replay:",
                        disabled=not feedback.strip(),
                        help="At the revision limit, rejecting ends the run without a draft.",
                    ):
                        graph.update_state(cfg, {"feedback": feedback, "approved": False})
                        stream_graph(None, cfg)
                        st.rerun()
                    if st.button("Approve and create Gmail draft", type="primary", icon=":material/check:"):
                        graph.update_state(cfg, {"approved": True})
                        graph.invoke(None, cfg)
                        st.rerun()
            elif values.get("draft_path"):
                path = Path(values["draft_path"])
                if path.exists():
                    st.download_button(
                        "Download .eml draft",
                        path.read_bytes(),
                        file_name=path.name,
                        mime="message/rfc822",
                        icon=":material/download:",
                    )
                st.caption(
                    "Mock Gmail writes an .eml file. The real version uses the `gmail.compose` OAuth scope, "
                    "which can create drafts but is technically incapable of sending."
                )

        if st.session_state.threads:
            st.divider()
            st.markdown("**Review queue**")
            queue = []
            for lbl, c in st.session_state.threads.items():
                s = graph.get_state(c)
                status = "Awaiting review" if s.next == ("review",) else ("Approved" if s.values.get("draft_id") else "Stopped")
                queue.append({"Application": lbl, "Status": status, "Revisions": s.values.get("revisions", 0)})
            st.dataframe(pd.DataFrame(queue), hide_index=True, alt="Review status of each drafted application")
