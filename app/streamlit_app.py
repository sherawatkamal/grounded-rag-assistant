"""Demonstration interface: ``streamlit run app/streamlit_app.py``."""

from __future__ import annotations

import html

import streamlit as st

from grounded_rag.config import Settings
from grounded_rag.llm import LLMError
from grounded_rag.pipeline import Answer, Assistant

REASONS = {
    "low_retrieval_similarity": "No passage was similar enough, so the model was not called.",
    "model_abstained": "The model judged the retrieved passages insufficient.",
    "no_verified_citation": "The model answered, but none of its quotes exist in the passages.",
    "malformed_output": "The model did not return a valid answer object.",
    "model_refused": "The model declined the request.",
}

st.set_page_config(page_title="Grounded RAG Assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the index")
def load(strategy: str) -> Assistant:
    return Assistant.from_settings(Settings(chunk_strategy=strategy))  # type: ignore[arg-type]


def highlight(answer: Answer, hit_index: int) -> str:
    """Mark verified quotes inside a passage, escaping everything else."""
    chunk = answer.hits[hit_index].chunk
    spans = sorted(
        (c.start - chunk.start, c.end - chunk.start)
        for c in answer.citations
        if c.chunk_id == chunk.chunk_id
    )
    out, position = [], 0
    for start, end in spans:
        start = max(start, position)
        if end <= start:
            continue
        out += [html.escape(chunk.text[position:start]), "<mark>"]
        out += [html.escape(chunk.text[start:end]), "</mark>"]
        position = end
    out.append(html.escape(chunk.text[position:]))
    return f"<div style='white-space:pre-wrap;font-size:.9rem'>{''.join(out)}</div>"


defaults = Settings()
with st.sidebar:
    st.header("Configuration")
    strategies = ["structured", "contextual", "fixed"]
    strategy = st.selectbox("Chunking", strategies, strategies.index(defaults.chunk_strategy))
    modes = ["hybrid", "dense", "bm25"]
    mode = st.selectbox("Retrieval", modes, modes.index(defaults.retrieval_mode))
    top_k = st.slider("Passages", 1, 10, min(defaults.top_k, 10))
    gate = st.slider("Minimum similarity", 0.0, 1.0, max(defaults.min_similarity, 0.0), 0.01)
    enforce = st.toggle("Require a verified quote", defaults.enforce_citations)
    base = load(strategy)
    st.caption(f"Model: {base.llm.model}")
    if defaults.llm_provider == "mock":
        st.warning("Mock provider: answers are extracted by word overlap, not by a model.")

assistant = Assistant(
    base.index,
    base.llm,
    base.settings.model_copy(
        update={
            "retrieval_mode": mode,
            "top_k": top_k,
            "min_similarity": gate,
            "enforce_citations": enforce,
        }
    ),
)

st.title("Grounded RAG Assistant")
st.caption("Answers questions about Kubernetes concepts from 34 documentation pages.")
with st.form("ask"):
    question = st.text_input(
        "Question", "I deleted a PVC but it is stuck in Terminating while my Pod is running. Why?"
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    try:
        with st.spinner("Retrieving and answering"):
            st.session_state["answer"] = assistant.ask(question)
    except LLMError as exc:
        st.session_state.pop("answer", None)
        st.error(f"The language model is unavailable: {exc}")

answer: Answer | None = st.session_state.get("answer")
if answer:
    if answer.status == "answered":
        # Plain text: Markdown in a poisoned document could otherwise load remote images.
        with st.container(border=True):
            st.text(answer.answer)
        for i, c in enumerate(answer.citations, start=1):
            where = f"{c.title} > {c.section}" if c.section else c.title
            st.markdown(f"**[{i}]** [{where}]({c.url})")
            st.text(f'"{" ".join(c.quote.split())}"')
    else:
        st.warning(answer.answer)
        st.caption(REASONS[answer.reason])
    if answer.rejected_citations:
        with st.expander(f"Rejected quotes ({len(answer.rejected_citations)})"):
            for r in answer.rejected_citations:
                st.text(f"{r.reason}: {r.quote}")

    columns = st.columns(4)
    columns[0].metric("Retrieval", f"{answer.retrieval_s * 1000:.0f} ms")
    columns[1].metric("Generation", f"{answer.generation_s:.1f} s")
    columns[2].metric(
        "Tokens in / out", f"{answer.usage.input_tokens} / {answer.usage.output_tokens}"
    )
    columns[3].metric("Best similarity", f"{answer.best_similarity:.2f}")

    st.subheader("Retrieved passages")
    cited = {c.chunk_id for c in answer.citations}
    for i, hit in enumerate(answer.hits):
        label = f"{i + 1}. {hit.chunk.title} > {hit.chunk.section or 'Introduction'}"
        mark = " (cited)" if hit.chunk.chunk_id in cited else ""
        with st.expander(f"{label}{mark}", expanded=hit.chunk.chunk_id in cited):
            st.caption(f"similarity {hit.similarity:.3f}, rank score {hit.score:.4f}")
            st.html(highlight(answer, i))
