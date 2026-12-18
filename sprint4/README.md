# Sprint 4: Streamlit apps for the Colab notebooks

Each Colab notebook in this folder now has its own Streamlit app.

| Notebook | App | What it shows |
|---|---|---|
| `Basics Langchain _ Chains and LECL.ipynb` | [langchain_chains/app.py](langchain_chains/app.py) | Simple, simple-sequential and sequential chains, a custom output parser, batch and stream calls, and a blog pipeline. A sidebar switch runs each one in **legacy** (`LLMChain`) or **LCEL** style. |
| `Agentic RAG + Agent Simple.ipynb` | [agentic_rag/app.py](agentic_rag/app.py) | A chat app. Questions go to your uploaded PDFs first (FAISS + MiniLM embeddings). If the PDFs don't answer, a ReAct agent picks Wikipedia, ArXiv, Tavily web search, a calculator or a text-length tool. |
| `Resume_analyzer_langchain.ipynb` | [resume_analyzer/app.py](resume_analyzer/app.py) | Resumes → structured profiles → TF-IDF prefilter → LLM fit scores → tailored resumes plus a guardrail audit → an application email you review in LangGraph (approve or reject with feedback) → a mock Gmail draft (`.eml`, never sent). |

## Setup (once)

All apps use the repo-root virtual environment `ai_training/.venv`. From the repo root:

```powershell
.venv\Scripts\python.exe -m pip install -r sprint4\requirements.txt
copy sprint4\.env.example sprint4\.env    # then fill in OPENROUTER_API_KEY (and TAVILY_API_KEY if you have one)
```

The apps look for keys in `sprint4/.env` first, then the repo-root `.env`, then `sprint5/.env`. You can also paste keys into each app's sidebar.

## Run

From the repo root:

```powershell
.venv\Scripts\streamlit.exe run sprint4\langchain_chains\app.py
.venv\Scripts\streamlit.exe run sprint4\agentic_rag\app.py
.venv\Scripts\streamlit.exe run sprint4\resume_analyzer\app.py
```

To run more than one at once, give each its own port, for example `--server.port 8502`.

## Streaming

Every app creates its model with `ChatOpenAI(streaming=True)`, so responses appear as they are generated:

- **LangChain chains**
  - LCEL chains use `st.write_stream(chain.stream(...))`.
  - Legacy `LLMChain`s stream through a callback handler (`on_llm_new_token`), with one box per LLM call. In multi-step chains, each step streams in its own box.
  - LCEL batch runs every input at the same time with `astream`, so the stories stream in parallel.
- **Agentic RAG:** the agent uses LangGraph's `stream_mode=["updates", "messages"]`. Each tool step appears when it starts and gets its result when it finishes, and the answer streams token by token. The PDF answer also streams, but its first tokens are held back so the `INSUFFICIENT_CONTEXT` reply never shows.
- **Resume analyzer:** the application email streams while it's being written. The `draft` node sends partial drafts with `get_stream_writer()`, and the app reads them with `graph.stream(stream_mode="custom")`. Extraction, scoring and tailoring are batched calls that return validated objects, so there is no text to stream on screen.

## Changes from the notebooks

- **Colab-only code was removed.** `google.colab.userdata`, `files.download` and the cloudflared tunnel are gone. Keys come from `.env` or the sidebar.
- **Agentic RAG**
  - The agent is built with `langchain.agents.create_agent`, which replaces the deprecated `langgraph.prebuilt.create_react_agent`.
  - Tools no longer write to `st.session_state`. The agent can run tools on worker threads, where Streamlit calls fail. Source URLs are now read from the tool output.
  - The Wikipedia tool sends its own User-Agent header, because Wikipedia's API rejects the library's default one.
  - The calculator and text-length tools from the notebook's first half are included.
- **Resume analyzer:** the notebook's LangGraph flow had a bug. After the first draft, the router saw `approved=False` and went straight back to `draft` until it hit the revision limit, so it never paused for review. The app adds an empty `review` node and pauses before it (`interrupt_before=["review"]`), so every draft now stops for a person to review.
