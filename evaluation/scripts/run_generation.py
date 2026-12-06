"""Run the configured model once per question and configuration, recording raw outputs.

The similarity gate and citation enforcement are switched off here. ``report.py`` replays them on
the recorded drafts, so policies are compared on identical model outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from common import RESULTS, ROOT, load_split, provenance

from grounded_rag.config import Settings
from grounded_rag.grounding import draft_schema, parse_draft
from grounded_rag.pipeline import Assistant

CONFIGS = {
    "fixed-k5": {"chunk_strategy": "fixed", "top_k": 5},
    "structured-k5": {"chunk_strategy": "structured", "top_k": 5},
    "structured-k10": {"chunk_strategy": "structured", "top_k": 10},
}
CLOSED_BOOK = (
    "Answer the question about Kubernetes in one to three sentences. If you do not know, set "
    '"sufficient" to false. Return only JSON: '
    '{"sufficient": true, "answer": "...", "citations": []}'
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["dev:structured-k5", "test:closed-book"] + [f"test:{c}" for c in CONFIGS],
    )
    args = parser.parse_args()
    for run in args.runs:
        split, name = run.split(":")
        if name not in (*CONFIGS, "closed-book"):
            sys.exit(f"unknown configuration {name!r}")
        settings = Settings(
            **(CONFIGS[name] if name != "closed-book" else {}),
            chunk_size=1000,
            chunk_overlap=150,
            embedder="sentence-transformers",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            retrieval_mode="hybrid",
            min_similarity=-1,
            enforce_citations=False,
            corpus_dir=ROOT / "data/corpus",
            index_dir=ROOT / "data/index",
        )
        if settings.llm_provider == "mock":
            sys.exit("refusing to record mock output as a model evaluation; set RAG_LLM_PROVIDER")
        assistant = Assistant.from_settings(settings)
        path = RESULTS / "generation" / f"{split}_{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = provenance(
            config=name,
            split=split,
            provider=settings.llm_provider,
            model=settings.llm_model,
            temperature=0 if settings.llm_provider == "openai-compatible" else None,
            settings=settings.model_dump(
                mode="json", exclude={"llm_api_key", "llm_base_url", "corpus_dir", "index_dir"}
            ),
        )
        with path.open("w") as out:
            out.write(json.dumps({"meta": meta}) + "\n")
            for row in load_split(split):
                if name == "closed-book":
                    started = time.perf_counter()
                    r = assistant.llm.complete(CLOSED_BOOK, row["question"], draft_schema())
                    try:
                        draft = parse_draft(r.text).model_dump()
                    except ValueError:
                        draft = None
                    record = {
                        "draft": draft,
                        "usage": {
                            "input_tokens": r.input_tokens,
                            "output_tokens": r.output_tokens,
                            "model_calls": 1,
                        },
                        "generation_s": time.perf_counter() - started,
                        "retrieval_s": 0.0,
                    }
                else:
                    answer = assistant.ask(row["question"])
                    record = answer.model_dump(
                        exclude={
                            "hits": {"__all__": {"chunk": {"index_text", "text", "url", "title"}}}
                        }
                    )
                out.write(json.dumps({"id": row["id"], **record}) + "\n")
                out.flush()
        print("finished", run, flush=True)


if __name__ == "__main__":
    main()
