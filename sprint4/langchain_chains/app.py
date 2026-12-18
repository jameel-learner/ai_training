"""LangChain chains playground.

Streamlit version of the notebook "Basics Langchain _ Chains and LECL.ipynb".
Runs every chain pattern from the notebook side by side in two styles:

* Legacy  - LLMChain / SimpleSequentialChain / SequentialChain (langchain_classic)
* LCEL    - prompt | llm | parser pipes (langchain_core)

Every response streams token by token (ChatOpenAI(streaming=True)):
* LCEL chains stream with   st.write_stream(chain.stream(inputs))
* Legacy chains stream via  a callback handler's on_llm_new_token()

Run from the repo root:
    .venv\\Scripts\\streamlit.exe run sprint4\\langchain_chains\\app.py
"""

from __future__ import annotations

import asyncio
import os
import re
import string
from pathlib import Path
from typing import Any
from uuid import UUID

import streamlit as st
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler

# ---------------------------------------------------------------------------
# Keys: sprint4/.env, then repo-root .env, then sprint5/.env (first one wins)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
for _env in (_HERE.parent / ".env", _HERE.parent.parent / ".env", _HERE.parent.parent / "sprint5" / ".env"):
    load_dotenv(_env, override=False)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku", "google/gemini-2.0-flash-001", "openai/gpt-4o"]
CURSOR = " ▌"

st.set_page_config(page_title="LangChain chains", page_icon=":material/link:", layout="wide")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "OpenRouter API key",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        type="password",
        help="Prefilled from .env when available.",
    )
    model = st.selectbox("Model", MODELS, accept_new_options=True)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max tokens", 100, 1500, 500, 50)
    style = st.segmented_control(
        "Chain style",
        ["Legacy", "LCEL"],
        default="LCEL",
        help="Legacy = LLMChain & friends from langchain_classic. LCEL = the modern pipe syntax.",
    )
    style = style or "LCEL"
    show_prompts = st.toggle(
        "Show filled prompts",
        value=True,
        help="Show each prompt template with its runtime values filled in, exactly as sent to the model.",
    )


@st.cache_resource(show_spinner=False)
def get_llm(model: str, api_key: str, temperature: float, max_tokens: int):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=OPENROUTER_BASE,
        api_key=api_key,
        streaming=True,  # tokens arrive as they are generated
    )


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Prompt inspector: template + runtime values -> the exact text the model gets
# ---------------------------------------------------------------------------
def values_from_filled(template: str, filled: str) -> dict[str, str]:
    """Recover each {variable}'s runtime value by matching the template against the filled text."""
    pattern, seen = "", []
    for literal, field, _, _ in string.Formatter().parse(template):
        pattern += re.escape(literal)
        if field:
            pattern += f"(?P={field})" if field in seen else f"(?P<{field}>.*?)"
            seen.append(field)
    match = re.fullmatch(pattern, filled, re.S)
    return match.groupdict() if match else {}


def show_prompt(template: str, messages: list, values: dict | None = None) -> None:
    """Expander with the filled prompt, the raw template and the runtime values."""
    if not show_prompts:
        return
    filled = "\n\n".join(str(m.content) for m in messages)
    values = values if values is not None else values_from_filled(template, filled)
    roles = ", ".join(m.type for m in messages)
    with st.expander("Prompt sent to the model", icon=":material/description:"):
        filled_tab, template_tab, values_tab = st.tabs(["Filled prompt", "Template", "Runtime values"])
        with filled_tab:
            st.code(filled, language=None, wrap_lines=True)
            st.caption(f"Sent as {len(messages)} message(s): `{roles}`. `{{variables}}` replaced with runtime values.")
        with template_tab:
            st.code(template, language=None, wrap_lines=True)
            st.caption("The reusable template; `{...}` are placeholders.")
        with values_tab:
            if values:
                st.table({"variable": [f"{{{k}}}" for k in values], "runtime value": [str(v) for v in values.values()]})
            else:
                st.caption("No variables.")


class StreamToStreamlit(BaseCallbackHandler):
    """Writes tokens from legacy chains into Streamlit as they arrive.

    Each LLM call (run) gets its own bordered box, labelled in order from `labels`,
    so multi-step chains (SequentialChain etc.) show every step streaming live.
    Runs are keyed by run_id, so batched calls (.apply) never mix their tokens.
    """

    def __init__(self, container, labels: list[str] | None = None, templates: list[str] | None = None):
        self.container = container
        self.labels = list(labels or [])
        self.templates = list(templates or [])
        self.runs: dict[UUID, dict[str, Any]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kwargs: Any) -> None:
        with self.container:
            box = st.container(border=True)
        if self.labels:
            box.markdown(f"**{self.labels.pop(0)}**")
        if self.templates:
            # `messages` is what LangChain actually sends: the template with values filled in
            with box:
                show_prompt(self.templates.pop(0), messages[0])
        self.runs[run_id] = {"slot": box.empty(), "text": ""}

    def on_llm_new_token(self, token: str, *, run_id: UUID, **kwargs: Any) -> None:
        run = self.runs.get(run_id)
        if run is not None:
            run["text"] += token
            run["slot"].markdown(run["text"] + CURSOR)

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        run = self.runs.get(run_id)
        if run is not None:
            run["slot"].markdown(run["text"])


def stream_legacy(chain, inputs: dict, labels: list[str] | None = None, templates: list[str] | None = None) -> dict:
    """Invoke a legacy chain while streaming each of its LLM calls (one template per call)."""
    handler = StreamToStreamlit(st.container(), labels, templates)
    return chain.invoke(inputs, config={"callbacks": [handler]})


def show_lcel_prompt(chain, inputs: dict) -> None:
    """Fill the chain's first step (the prompt template) with the inputs, as chain.stream() will."""
    prompt = chain.first
    values = {k: inputs[k] for k in prompt.input_variables}
    show_prompt(prompt.messages[0].prompt.template, prompt.format_messages(**values), values)


def stream_lcel(chain, inputs: dict, label: str | None = None) -> str:
    """Stream an LCEL chain that ends in StrOutputParser; returns the full text."""
    with st.container(border=True):
        if label:
            st.markdown(f"**{label}**")
        show_lcel_prompt(chain, inputs)
        return str(st.write_stream(chain.stream(inputs)))


def show_code(code: str) -> None:
    with st.expander("Show the code for this chain", icon=":material/code:"):
        st.code(code, language="python")


st.title(":material/link: LangChain chains playground")
st.caption(
    "Every chain pattern from the *Chains and LCEL* notebook, streamed token by token. Switch **Chain style** "
    "in the sidebar to run the same task with legacy `LLMChain` classes or with modern LCEL pipes."
)

if not api_key:
    st.warning("Add your OpenRouter API key in the sidebar (or in `sprint4/.env`) to run the chains.")
    st.stop()

llm = get_llm(model, api_key, temperature, max_tokens)

# Lazy imports so the page renders before the heavier libraries load.
from langchain_core.output_parsers import BaseOutputParser, StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate  # noqa: E402


class ListOutputParser(BaseOutputParser[list[str]]):
    """Custom parser from the notebook: turn a bullet list into a Python list."""

    def parse(self, text: str) -> list[str]:
        return [line.strip("-*• ").strip() for line in text.strip().split("\n") if line.strip()]


simple_tab, simple_seq_tab, seq_tab, parser_tab, batch_tab, blog_tab = st.tabs(
    [
        "Simple chain",
        "Simple sequential",
        "Sequential (named outputs)",
        "Custom output parser",
        "Batch execution",
        "Blog pipeline",
    ]
)

# ---------------------------------------------------------------------------
# 1. Simple chain
# ---------------------------------------------------------------------------
with simple_tab:
    st.subheader("1. Simple chain - one input, one output")
    with st.form("simple_form"):
        topic = st.text_input("Story topic", "a robot learning to paint")
        go = st.form_submit_button("Write story", icon=":material/play_arrow:", type="primary")

    story_template = "Write a short creative story (2-3 sentences) about {topic}. Make it interesting and engaging."
    if style == "Legacy":
        show_code(
            'story_prompt = PromptTemplate(input_variables=["topic"], template="...{topic}...")\n'
            "simple_chain = LLMChain(llm=llm, prompt=story_prompt)\n"
            "# streaming: tokens reach a callback handler's on_llm_new_token()\n"
            'result = simple_chain.invoke({"topic": topic}, config={"callbacks": [handler]})["text"]'
        )
    else:
        show_code(
            'story_prompt = ChatPromptTemplate.from_template("...{topic}...")\n'
            "simple_chain = story_prompt | llm | StrOutputParser()\n"
            'st.write_stream(simple_chain.stream({"topic": topic}))'
        )

    if go:
        if style == "Legacy":
            from langchain_classic.chains import LLMChain

            chain = LLMChain(llm=llm, prompt=PromptTemplate(input_variables=["topic"], template=story_template))
            stream_legacy(chain, {"topic": topic}, ["Generated story"], [story_template])
        else:
            chain = ChatPromptTemplate.from_template(story_template) | llm | StrOutputParser()
            stream_lcel(chain, {"topic": topic}, "Generated story")

# ---------------------------------------------------------------------------
# 2. Simple sequential chain
# ---------------------------------------------------------------------------
with simple_seq_tab:
    st.subheader("2. Simple sequential chain - output of chain 1 becomes input of chain 2")
    with st.form("simple_seq_form"):
        industry = st.text_input("Industry", "Wellness clinic in Nizampet Hyderabad")
        go = st.form_submit_button("Generate slogan", icon=":material/play_arrow:", type="primary")

    idea_template = (
        "Generate a creative business idea for the industry: {industry}.\n"
        "Provide just the business idea in one sentence."
    )
    slogan_template = (
        "Create a catchy marketing slogan for this business idea: {business_idea}.\n"
        "Make it memorable and under 10 words."
    )
    if style == "Legacy":
        show_code(
            'idea_chain = LLMChain(llm=llm, prompt=idea_prompt, output_key="business_idea")\n'
            'slogan_chain = LLMChain(llm=llm, prompt=slogan_prompt, output_key="marketing_slogan")\n'
            "chain = SimpleSequentialChain(chains=[idea_chain, slogan_chain])\n"
            "# SimpleSequentialChain hides the intermediate idea - but the callback\n"
            "# handler sees BOTH LLM calls, so both stream on screen.\n"
            'slogan = chain.invoke({"input": industry}, config={"callbacks": [handler]})["output"]'
        )
    else:
        show_code(
            "idea_chain = idea_prompt | llm | StrOutputParser()\n"
            "slogan_chain = slogan_prompt | llm | StrOutputParser()\n\n"
            "# the lambda turns idea_chain's plain string into the dict slogan_chain expects\n"
            'chain = idea_chain | (lambda idea: {"business_idea": idea}) | slogan_chain\n'
            "# .stream() on a composed chain streams the LAST step; to see both steps\n"
            "# stream, run them one after another:\n"
            'idea = st.write_stream(idea_chain.stream({"industry": industry}))\n'
            'st.write_stream(slogan_chain.stream({"business_idea": idea}))'
        )

    if go:
        if style == "Legacy":
            from langchain_classic.chains import LLMChain, SimpleSequentialChain

            idea_chain = LLMChain(
                llm=llm,
                prompt=PromptTemplate(input_variables=["industry"], template=idea_template),
                output_key="business_idea",
            )
            slogan_chain = LLMChain(
                llm=llm,
                prompt=PromptTemplate(input_variables=["business_idea"], template=slogan_template),
                output_key="marketing_slogan",
            )
            stream_legacy(
                SimpleSequentialChain(chains=[idea_chain, slogan_chain]),
                {"input": industry},
                ["Step 1 - business idea", "Step 2 - marketing slogan"],
                [idea_template, slogan_template],
            )
        else:
            idea_chain = ChatPromptTemplate.from_template(idea_template) | llm | StrOutputParser()
            slogan_chain = ChatPromptTemplate.from_template(slogan_template) | llm | StrOutputParser()
            idea = stream_lcel(idea_chain, {"industry": industry}, "Step 1 - business idea")
            stream_lcel(slogan_chain, {"business_idea": idea}, "Step 2 - marketing slogan")

# ---------------------------------------------------------------------------
# 3. Sequential chain with named inputs / outputs
# ---------------------------------------------------------------------------
with seq_tab:
    st.subheader("3. Sequential chain - several named inputs and outputs")
    with st.form("seq_form"):
        c1, c2 = st.columns(2)
        product_name = c1.text_input("Product", "Smart Fitness Mirror")
        target_market = c2.text_input("Target market", "health-conscious millennials in metro Hyderabad")
        go = st.form_submit_button("Build business plan", icon=":material/play_arrow:", type="primary")

    analysis_t = (
        "Analyze this product concept:\nProduct: {product_name}\nTarget Market: {target_market}\n\n"
        "Provide a brief market analysis (2-3 sentences)."
    )
    pricing_t = (
        "Based on this market analysis: {market_analysis}\n\n"
        "Suggest a pricing strategy for {product_name}.\nInclude price range and reasoning (2-3 sentences)."
    )
    plan_t = (
        "Create a concise business plan summary using:\n\nProduct: {product_name}\nTarget Market: {target_market}\n"
        "Market Analysis: {market_analysis}\nPricing Strategy: {pricing_strategy}\n\n"
        "Summarize in 3-4 sentences focusing on key opportunities."
    )
    labels = [
        ":material/query_stats: Market analysis",
        ":material/sell: Pricing strategy",
        ":material/business_center: Business plan",
    ]
    if style == "Legacy":
        show_code(
            "sequential_chain = SequentialChain(\n"
            "    chains=[analysis_chain, pricing_chain, business_plan_chain],\n"
            '    input_variables=["product_name", "target_market"],\n'
            '    output_variables=["market_analysis", "pricing_strategy", "business_plan"],\n'
            ")\nresult = sequential_chain.invoke(inputs, config={'callbacks': [handler]})"
        )
    else:
        show_code(
            "state = {'product_name': ..., 'target_market': ...}\n"
            "state['market_analysis'] = st.write_stream(analysis_chain.stream(state))\n"
            "state['pricing_strategy'] = st.write_stream(pricing_chain.stream(state))\n"
            "state['business_plan'] = st.write_stream(business_plan_chain.stream(state))\n"
            "# state is passed forward manually"
        )

    if go:
        inputs = {"product_name": product_name, "target_market": target_market}
        if style == "Legacy":
            from langchain_classic.chains import LLMChain, SequentialChain

            seq = SequentialChain(
                chains=[
                    LLMChain(llm=llm, prompt=PromptTemplate.from_template(analysis_t), output_key="market_analysis"),
                    LLMChain(llm=llm, prompt=PromptTemplate.from_template(pricing_t), output_key="pricing_strategy"),
                    LLMChain(llm=llm, prompt=PromptTemplate.from_template(plan_t), output_key="business_plan"),
                ],
                input_variables=["product_name", "target_market"],
                output_variables=["market_analysis", "pricing_strategy", "business_plan"],
            )
            stream_legacy(seq, inputs, labels, [analysis_t, pricing_t, plan_t])
        else:
            state = dict(inputs)
            for key, template, label in zip(
                ["market_analysis", "pricing_strategy", "business_plan"], [analysis_t, pricing_t, plan_t], labels
            ):
                state[key] = stream_lcel(ChatPromptTemplate.from_template(template) | llm | StrOutputParser(), state, label)

# ---------------------------------------------------------------------------
# 4. Custom output parser
# ---------------------------------------------------------------------------
with parser_tab:
    st.subheader("4. Custom output parser - text in, Python list out")
    with st.form("parser_form"):
        c1, c2 = st.columns([3, 1])
        idea_topic = c1.text_input("Topic", "new creative team building activities")
        count = c2.number_input("How many ideas", 1, 15, 5)
        go = st.form_submit_button("Generate ideas", icon=":material/play_arrow:", type="primary")

    list_t = "Generate {count} creative ideas for {topic}. Format as a bullet list with - in front of each item."
    show_code(
        "class ListOutputParser(BaseOutputParser):\n"
        "    def parse(self, text):\n"
        "        return [line.strip('- ').strip() for line in text.strip().split('\\n') if line.strip()]\n\n"
        + (
            "list_chain = LLMChain(llm=llm, prompt=list_prompt, output_parser=ListOutputParser())"
            if style == "Legacy"
            else "# A custom parser only sees the full text, so stream the raw text first, then parse it:\n"
            "raw = st.write_stream((list_prompt | llm | StrOutputParser()).stream(inputs))\n"
            "ideas = ListOutputParser().parse(raw)"
        )
    )
    if go:
        inputs = {"topic": idea_topic, "count": count}
        if style == "Legacy":
            from langchain_classic.chains import LLMChain

            chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template(list_t), output_parser=ListOutputParser())
            ideas = stream_legacy(chain, inputs, ["Raw model output (streaming)"], [list_t])["text"]
        else:
            raw = stream_lcel(
                ChatPromptTemplate.from_template(list_t) | llm | StrOutputParser(), inputs, "Raw model output (streaming)"
            )
            ideas = ListOutputParser().parse(raw)
        st.caption(f"Parser returned a `{type(ideas).__name__}` with {len(ideas)} items")
        st.json(ideas)

# ---------------------------------------------------------------------------
# 5. Batch execution
# ---------------------------------------------------------------------------
with batch_tab:
    st.subheader("5. Batch execution - many inputs at once")
    st.markdown(
        "Legacy chains batch with `.apply()` (calls run one after another). LCEL runs the calls "
        "**concurrently** - here with `.astream()` per input under `asyncio.gather`, so every story streams in parallel."
    )
    with st.form("batch_form"):
        topics_text = st.text_area("Topics (one per line)", "a singing tree\na dancing cloud\na wise old computer")
        go = st.form_submit_button("Run batch", icon=":material/play_arrow:", type="primary")

    show_code(
        "results = simple_chain.apply([{'topic': t} for t in topics], callbacks=[handler])"
        if style == "Legacy"
        else "async def stream_one(topic, slot):\n"
        "    text = ''\n"
        "    async for chunk in simple_chain.astream({'topic': topic}):\n"
        "        text += chunk\n"
        "        slot.markdown(text)\n\n"
        "await asyncio.gather(*(stream_one(t, slot) for t, slot in zip(topics, slots)))\n"
        "# non-streaming equivalent: simple_chain.batch(inputs, config={'max_concurrency': 5})"
    )

    if go:
        topics = [t.strip() for t in topics_text.splitlines() if t.strip()]
        if style == "Legacy":
            from langchain_classic.chains import LLMChain

            chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template(story_template))
            chain.apply([{"topic": t} for t in topics], callbacks=[StreamToStreamlit(st.container(), topics, [story_template] * len(topics))])
        else:
            chain = ChatPromptTemplate.from_template(story_template) | llm | StrOutputParser()
            slots = []
            for t in topics:
                box = st.container(border=True)
                box.markdown(f"**{t}**")
                with box:
                    show_lcel_prompt(chain, {"topic": t})
                slots.append(box.empty())

            async def stream_one(topic: str, slot) -> None:
                text = ""
                async for chunk in chain.astream({"topic": topic}):
                    text += chunk
                    slot.markdown(text + CURSOR)
                slot.markdown(text)

            async def stream_all() -> None:
                await asyncio.gather(*(stream_one(t, s) for t, s in zip(topics, slots)))

            asyncio.run(stream_all())

# ---------------------------------------------------------------------------
# 6. Blog pipeline (LCEL practical example)
# ---------------------------------------------------------------------------
with blog_tab:
    st.subheader("6. Practical example - blog post pipeline")
    st.caption("Topics -> outline -> introduction. Always uses LCEL, as in the notebook.")
    with st.form("blog_form"):
        subject = st.text_input("Subject", "artificial intelligence in healthcare")
        go = st.form_submit_button("Create blog intro", icon=":material/play_arrow:", type="primary")
    show_code(
        "topic_generator = ChatPromptTemplate.from_template('Generate 3 ... {subject}') | llm | StrOutputParser()\n"
        "outline_generator = ChatPromptTemplate.from_template('From these topics: {topics} ...') | llm | StrOutputParser()\n"
        "intro_writer = ChatPromptTemplate.from_template('Based on this outline: {outline} ...') | llm | StrOutputParser()\n\n"
        "topics = st.write_stream(topic_generator.stream({'subject': subject}))\n"
        "outline = st.write_stream(outline_generator.stream({'topics': topics}))\n"
        "introduction = st.write_stream(intro_writer.stream({'outline': outline}))"
    )
    if go:
        stages = [
            ("topics", "Generate 3 engaging blog post topics about {subject}. List them numbered 1-3.", "Topics"),
            (
                "outline",
                "From these topics: {topics}\n\nPick the first topic and create a detailed outline with 4 main points.",
                "Outline",
            ),
            (
                "introduction",
                "Based on this outline: {outline}\n\nWrite an engaging introduction paragraph (3-4 sentences).",
                "Introduction",
            ),
        ]
        state: dict[str, str] = {"subject": subject}
        for key, template, label in stages:
            state[key] = stream_lcel(ChatPromptTemplate.from_template(template) | llm | StrOutputParser(), state, label)
