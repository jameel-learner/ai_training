"""Agentic RAG chat.

Streamlit version of the notebook "Agentic RAG + Agent Simple.ipynb".

* Optional PDFs are indexed into FAISS with HuggingFace sentence-transformer embeddings.
* Responses stream token by token (ChatOpenAI(streaming=True)); the agent streams
  with LangGraph stream_mode=["updates", "messages"] so tool steps appear live.
* Each question is first answered from the PDFs (RAG). If the PDFs lack the answer,
  a ReAct agent picks the best tool: Wikipedia, ArXiv, Tavily web search, or the
  simple calculator / text-length tools from the first half of the notebook.

Run from the repo root:
    .venv\\Scripts\\streamlit.exe run sprint4\\agentic_rag\\app.py
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

_HERE = Path(__file__).resolve().parent
for _env in (_HERE.parent / ".env", _HERE.parent.parent / ".env", _HERE.parent.parent / "sprint5" / ".env"):
    load_dotenv(_env, override=False)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODELS = ["openai/gpt-4o", "openai/gpt-4o-mini", "anthropic/claude-3.5-haiku", "google/gemini-2.0-flash-001"]

AGENT_SYSTEM_PROMPT = """You are a research assistant with these tools:
1. wikipedia_search - biographical info, historical facts, established concepts, any encyclopedic topic.
2. arxiv_search - academic papers, recent ML/AI/science/engineering research.
3. tavily_search - current events, news, weather, or anything time-sensitive (only if available).
4. calculator - arithmetic. 5. text_length - count characters in a text.

Always pick the most appropriate tool. Prefer wikipedia_search for factual/biographical queries,
arxiv_search for research topics, and only use tavily_search when real-time information is needed.
Cite the sources you used."""

RAG_PROMPT = """You must answer using ONLY the context below.
If the context does not contain sufficient information, respond with exactly: INSUFFICIENT_CONTEXT

Context:
{context}

Question: {question}

Answer:"""

SENTINEL = "INSUFFICIENT_CONTEXT"
CURSOR = " ▌"

TOOL_META = {
    "wikipedia_search": (":material/menu_book:", "Wikipedia"),
    "arxiv_search": (":material/science:", "ArXiv"),
    "tavily_search": (":material/travel_explore:", "Web search (Tavily)"),
    "calculator": (":material/calculate:", "Calculator"),
    "text_length": (":material/text_fields:", "Text length"),
}

st.set_page_config(page_title="Agentic RAG", page_icon=":material/hub:", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "source", "urls", "steps"}]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    openrouter_key = st.text_input("OpenRouter API key", value=os.getenv("OPENROUTER_API_KEY", ""), type="password")
    tavily_key = st.text_input(
        "Tavily API key (optional)",
        value=os.getenv("TAVILY_API_KEY", ""),
        type="password",
        help="Without it the agent still has Wikipedia, ArXiv, calculator and text length.",
    )
    model = st.selectbox("Model", MODELS, accept_new_options=True)

    st.subheader("Documents")
    uploaded_files = st.file_uploader("PDFs for RAG context (optional)", type=["pdf"], accept_multiple_files=True)
    max_distance = st.slider(
        "Relevance cutoff (L2 distance)",
        0.3,
        2.0,
        1.0,
        0.05,
        help="FAISS chunks farther than this from the question are ignored. Lower = stricter.",
    )

    st.subheader("How sources are chosen")
    st.markdown(
        "- Questions about uploaded PDFs :material/arrow_forward: **RAG first**, then fallback\n"
        '- "Who is Einstein?" :material/arrow_forward: Wikipedia\n'
        '- "Latest research on quantum computing" :material/arrow_forward: ArXiv\n'
        "- \"Today's weather in Hyderabad\" :material/arrow_forward: Web search\n"
        '- "What is 24 / 4 * 5 + 2**3?" :material/arrow_forward: Calculator'
    )
    if st.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource(show_spinner=False, max_entries=8)
def build_index(files: tuple[tuple[str, bytes], ...]):
    """Index PDFs into FAISS. Cached on file names + contents, so reruns are free."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files:
            path = os.path.join(tmp, name)
            with open(path, "wb") as f:
                f.write(data)
            for d in PyPDFLoader(path).load():
                d.metadata["source"] = name
                docs.append(d)
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    if not chunks:
        return None, 0
    return FAISS.from_documents(chunks, get_embeddings()), len(chunks)


@st.cache_resource(show_spinner=False)
def get_llm(model: str, api_key: str):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, temperature=0, base_url=OPENROUTER_BASE, api_key=api_key, streaming=True)


@st.cache_resource(show_spinner=False)
def get_agent(model: str, api_key: str, tavily_key: str):
    """Build the ReAct agent. Tools return plain strings and never touch st.*,
    because the agent may run them on worker threads."""
    import arxiv
    import wikipedia
    from langchain.agents import create_agent
    from langchain_core.tools import tool

    @tool
    def calculator(expression: str) -> str:
        """Does math calculations. Pass a mathematical expression like '25 * 4'."""
        if not all(c in "0123456789+-*/(). " for c in expression):
            return "Error: Invalid characters in expression"
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - chars are whitelisted
        except Exception as e:
            return f"Error in calculation: {e}"

    @tool
    def text_length(text: str) -> str:
        """Counts the length of the provided text in characters."""
        return f"Length: {len(text)} characters"

    @tool
    def wikipedia_search(query: str) -> str:
        """Search Wikipedia for encyclopedic information: people, places, history, science concepts."""
        wikipedia.set_lang("en")
        # Wikipedia's API rejects the library's default User-Agent; send a descriptive one.
        wikipedia.set_user_agent("agentic-rag-demo/1.0 (educational Streamlit app)")
        try:
            candidates = wikipedia.search(query, results=3) or wikipedia.search(" ".join(query.split()[:3]), results=3)
        except Exception as e:
            return f"ERROR: {e}"
        for name in candidates:
            try:
                page = wikipedia.page(name, auto_suggest=False)
            except wikipedia.exceptions.DisambiguationError as e:
                if not e.options:
                    continue
                try:
                    page = wikipedia.page(e.options[0], auto_suggest=False)
                except Exception:
                    continue
            except Exception:
                continue
            summary = " ".join(re.split(r"(?<=[.!?])\s+", page.summary)[:5])
            return f"Wikipedia: {page.title}\n\n{summary}\n\nSource: {page.url}"
        return "NO_RESULTS: No Wikipedia articles found."

    @tool
    def arxiv_search(query: str) -> str:
        """Search ArXiv for academic papers and technical research in ML, AI, physics, math, or engineering."""
        try:
            client = arxiv.Client()
            results = list(client.results(arxiv.Search(query=query, max_results=5)))
            if not results:
                simplified = " ".join(query.replace('"', "").split()[:5])
                results = list(client.results(arxiv.Search(query=simplified, max_results=5)))
        except Exception as e:
            return f"ERROR: {e}"
        if not results:
            return "NO_RESULTS: No papers found on ArXiv."
        out = []
        for i, r in enumerate(results, 1):
            authors = ", ".join(a.name for a in r.authors[:3])
            out.append(
                f"{i}. {r.title}\nAuthors: {authors}\nPublished: {r.published:%Y-%m-%d}\n"
                f"Abstract: {r.summary[:300]}...\nSource: {r.entry_id}\n"
            )
        return "\n".join(out)

    tools = [wikipedia_search, arxiv_search, calculator, text_length]

    if tavily_key:
        from tavily import TavilyClient

        tavily_client = TavilyClient(api_key=tavily_key)

        @tool
        def tavily_search(query: str) -> str:
            """Search the web for current events, news, weather, or real-time information."""
            try:
                results = tavily_client.search(query).get("results", [])
            except Exception as e:
                return f"ERROR: {e}"
            if not results:
                return "NO_RESULTS: No search results found."
            return "\n".join(
                f"{i}. {r.get('title', 'No title')}\n{r.get('content', '')}\nSource: {r.get('url', '')}\n"
                for i, r in enumerate(results[:5], 1)
            )

        tools.insert(0, tavily_search)

    return create_agent(get_llm(model, api_key), tools, system_prompt=AGENT_SYSTEM_PROMPT)


def chunk_text(chunk) -> str:
    """Text of a streamed message chunk (content can be a string or a list of parts)."""
    if isinstance(chunk.content, str):
        return chunk.content
    return "".join(p.get("text", "") for p in chunk.content if isinstance(p, dict) and p.get("type") == "text")


def render_extras(msg: dict) -> None:
    """Source badge, tool steps and source links under an assistant message."""
    if msg.get("source"):
        st.badge(msg["source"], icon=msg.get("icon", ":material/smart_toy:"), color="blue")
    if msg.get("urls"):
        with st.expander("Sources", icon=":material/link:", type="compact"):
            for url in msg["urls"]:
                st.markdown(f"- {url}")
    if msg.get("chunks"):
        with st.expander("Source passages", icon=":material/description:", type="compact"):
            for c in msg["chunks"]:
                st.markdown(f"**{c['file']}** - page {c['page']} - distance {c['score']:.2f}")
                st.caption(c["text"])


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title(":material/hub: Agentic RAG")
st.caption(
    "Ask anything. Uploaded PDFs are searched first; otherwise a ReAct agent chooses between "
    "Wikipedia, ArXiv, web search and simple utility tools."
)

if not openrouter_key:
    st.warning("Add your OpenRouter API key in the sidebar (or in `sprint4/.env`) to start.")
    st.stop()

vectorstore = None
if uploaded_files:
    files_key = tuple((f.name, f.getvalue()) for f in uploaded_files)
    digest = hashlib.sha1(b"".join(d for _, d in files_key)).hexdigest()[:8]
    with st.spinner(f"Indexing {len(uploaded_files)} PDF(s)..."):
        try:
            vectorstore, n_chunks = build_index(files_key)
        except Exception as e:
            st.error(f"Could not index the PDFs: {e}")
            n_chunks = 0
    if vectorstore is not None:
        st.success(f"{len(uploaded_files)} PDF(s) indexed into {n_chunks} chunks (index `{digest}`).")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_extras(msg)

SUGGESTIONS = {
    ":material/person: Who is Ada Lovelace?": "Who is Ada Lovelace?",
    ":material/science: Recent research on retrieval-augmented generation": "Find recent research papers on retrieval-augmented generation evaluation",
    ":material/calculate: What is 24 / 4 * 5 + 2**3?": "What is 24 / 4 * 5 + 2**3 ?",
}

prompt = st.chat_input("Ask a question", submit_mode="disable")
if not st.session_state.messages:
    suggestions = st.empty()
    picked = suggestions.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed")
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()

if prompt:
    from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply: dict = {"role": "assistant", "content": ""}
    with st.chat_message("assistant"):
        start = time.time()
        thinking = st.status(":shimmer[Thinking]", type="compact")  # tool / retrieval steps go in here
        answer_slot = st.empty()  # the answer streams in here, below the steps

        # ---- Step 1: RAG over uploaded PDFs (streamed) ------------------------
        if vectorstore is not None:
            with thinking, st.status("Searching your PDFs", type="step") as s:
                hits = vectorstore.similarity_search_with_score(prompt, k=5)
                relevant = [(d, float(score)) for d, score in hits if score < max_distance]
                s.update(
                    label=f"Found {len(relevant)} relevant PDF passages" if relevant else "No relevant PDF passages",
                    state="complete",
                )
            if relevant:
                context = "\n\n".join(d.page_content for d, _ in relevant)
                rag_chain = ChatPromptTemplate.from_template(RAG_PROMPT) | get_llm(model, openrouter_key) | StrOutputParser()
                text, buffer = "", ""
                for chunk in rag_chain.stream({"context": context, "question": prompt}):
                    if text:
                        text += chunk
                        answer_slot.markdown(text + CURSOR)
                        continue
                    # Hold tokens back until we know the reply is not the INSUFFICIENT_CONTEXT sentinel.
                    buffer += chunk
                    head = buffer.lstrip()
                    if SENTINEL.startswith(head):
                        continue
                    if head.startswith(SENTINEL):
                        break
                    text = buffer
                    answer_slot.markdown(text + CURSOR)
                if len(text.strip()) > 20:
                    reply.update(
                        content=text.strip(),
                        source="Uploaded PDFs",
                        icon=":material/description:",
                        chunks=[
                            {
                                "file": d.metadata.get("source", "PDF"),
                                "page": d.metadata.get("page", "?"),
                                "score": score,
                                "text": d.page_content[:300] + ("..." if len(d.page_content) > 300 else ""),
                            }
                            for d, score in relevant
                        ],
                    )
                else:
                    answer_slot.empty()
            if not reply["content"]:
                with thinking:
                    st.status("PDFs don't answer this - falling back to tools", type="step", state="complete")

        # ---- Step 2: ReAct agent with tools (streamed) -------------------------
        if not reply["content"]:
            agent = get_agent(model, openrouter_key, tavily_key)
            history = [
                HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
                for m in st.session_state.messages[-7:-1]  # short memory of the conversation
            ]
            text, tools_used, urls, steps = "", [], [], {}
            try:
                # "updates" -> one event per finished node (tool calls, tool results)
                # "messages" -> LLM tokens as they are generated
                for mode, data in agent.stream(
                    {"messages": [*history, HumanMessage(prompt)]}, stream_mode=["updates", "messages"]
                ):
                    if mode == "messages":
                        chunk, _meta = data
                        if isinstance(chunk, AIMessageChunk) and not chunk.tool_call_chunks:
                            token = chunk_text(chunk)
                            if token:
                                text += token
                                answer_slot.markdown(text + CURSOR)
                        continue
                    for update in data.values():
                        for m in (update or {}).get("messages", []):
                            if isinstance(m, AIMessage) and m.tool_calls:
                                text = ""  # drop any preamble the model wrote before calling tools
                                answer_slot.empty()
                                for call in m.tool_calls:
                                    _, label = TOOL_META.get(call["name"], (":material/build:", call["name"]))
                                    args = ", ".join(map(str, call["args"].values()))
                                    with thinking:
                                        steps[call["id"]] = st.status(f"{label}: {args}", type="step")
                                    tools_used.append(call["name"])
                            elif isinstance(m, ToolMessage):
                                urls += re.findall(r"Source: (\S+)", str(m.content))
                                step = steps.get(m.tool_call_id)
                                if step is not None:
                                    with step:
                                        st.caption(str(m.content)[:600])
                                    step.update(state="complete")
                last_tool = tools_used[-1] if tools_used else None
                icon, source = TOOL_META.get(last_tool, (":material/smart_toy:", "Model knowledge (no tool used)"))
                reply.update(content=text or "No response", source=source, icon=icon, urls=list(dict.fromkeys(urls)))
            except Exception as e:
                reply.update(content=f"Agent error: {e}", source="Error", icon=":material/error:")

        thinking.update(label=f"Thought for {time.time() - start:.0f} seconds", state="complete")
        answer_slot.markdown(reply["content"])
        render_extras(reply)
    st.session_state.messages.append(reply)
