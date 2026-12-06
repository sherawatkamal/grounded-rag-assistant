"""Compute every reported number from raw results and draw the plots. No model calls."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
from common import (
    RESULTS,
    ROOT,
    completion_rank,
    correct,
    holds,
    load_split,
    mean,
    wilson,
    write_json,
)

from grounded_rag.chunking import Chunk, chunk_document
from grounded_rag.config import Settings
from grounded_rag.corpus import load_corpus
from grounded_rag.grounding import Draft, verify_citations
from grounded_rag.pipeline import decide
from grounded_rag.retrieval import Hit

matplotlib.use("Agg")
ASSETS = ROOT / "assets"
INK, BLUE, ORANGE, GREY = "#222222", "#2a6fbb", "#d9772b", "#9aa3ad"


def load_run(split: str, name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = (RESULTS / "generation" / f"{split}_{name}.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    rows = {r["id"]: r for r in load_split(split)}
    if {r["id"] for r in records[1:]} != set(rows):
        raise SystemExit(f"{split}_{name} is incomplete")
    return records[0]["meta"], [{**r, "label": rows[r["id"]]} for r in records[1:]]


def calibrate() -> dict[str, Any]:
    """Pick the highest gate that rejects no answerable development question."""
    _, rows = load_run("dev", "structured-k5")
    yes = [r["best_similarity"] for r in rows if r["label"]["answerable"]]
    no = [r["best_similarity"] for r in rows if not r["label"]["answerable"]]
    threshold = int(min(yes) * 100) / 100
    return {
        "threshold": threshold,
        "dev_answerable_min": min(yes),
        "dev_unanswerable_rejected": mean([s < threshold for s in no]),
        "dev_answerable": yes,
        "dev_unanswerable": no,
    }


def chunks_for(strategy: str) -> dict[str, Chunk]:
    return {
        c.chunk_id: c
        for doc in load_corpus(ROOT / "data/corpus")
        for c in chunk_document(doc, strategy)  # type: ignore[arg-type]
    }


def verify(row: dict[str, Any], chunks: dict[str, Chunk]) -> tuple[list[Any], list[Any]]:
    """Re-verify the recorded draft, so abstentions and answers are treated alike."""
    if not row["draft"] or "hits" not in row:
        return [], []
    hits = [
        Hit(chunk=chunks[h["chunk"]["chunk_id"]], score=h["score"], similarity=h["similarity"])
        for h in row["hits"]
    ]
    return verify_citations(Draft.model_validate(row["draft"]), hits)


def score(
    rows: list[dict[str, Any]], chunks: dict[str, Chunk], gate: float, enforce: bool
) -> dict[str, Any]:
    settings = Settings(min_similarity=gate, enforce_citations=enforce)
    details, tokens_in, tokens_out, latency = [], 0, 0, []
    for r in rows:
        label = r["label"]
        draft = Draft.model_validate(r["draft"]) if r["draft"] else None
        valid, rejected = verify(r, chunks)
        reason = decide(draft, valid, r.get("best_similarity", 1.0), settings)
        answered = reason == "answered"
        regions = [
            (h["chunk"]["doc_id"], h["chunk"]["start"], h["chunk"]["end"])
            for h in r.get("hits", [])
        ]
        cited = [(c.doc_id, c.start, c.end) for c in valid]
        details.append(
            {
                "id": r["id"],
                "answerable": label["answerable"],
                "answered": answered,
                "reason": reason,
                "correct": bool(
                    answered and draft and label["answerable"] and correct(draft.answer, label)
                ),
                "evidence_retrieved": label["answerable"]
                and completion_rank(regions, label["spans"]) is not None,
                "cites_gold": any(holds(c, s) for c in cited for g in label["spans"] for s in g),
                "valid_quotes": len(valid),
                "rejected_quotes": [q.model_dump() for q in rejected],
                "answer": draft.answer if draft else None,
            }
        )
        called = reason != "low_retrieval_similarity"
        tokens_in += called * r["usage"]["input_tokens"]
        tokens_out += called * r["usage"]["output_tokens"]
        latency.append(r["retrieval_s"] + called * r["generation_s"])
    yes = [d for d in details if d["answerable"]]
    no = [d for d in details if not d["answerable"]]
    replied = [d for d in details if d["answered"]]
    replied_yes = [d for d in yes if d["answered"]]
    good = sum(d["valid_quotes"] for d in replied)
    total = good + sum(len(d["rejected_quotes"]) for d in replied)
    abstained = sum(not d["answered"] for d in no)
    return {
        "answer_correctness": mean([d["correct"] for d in yes]),
        "answer_correctness_ci95": wilson(sum(d["correct"] for d in yes), len(yes)),
        "coverage": mean([d["answered"] for d in yes]),
        "precision_when_answering": mean([d["correct"] for d in replied]),
        "abstention_on_unanswerable": abstained / len(no),
        "abstention_on_unanswerable_ci95": wilson(abstained, len(no)),
        "overall_decision_accuracy": mean([d["answered"] == d["answerable"] for d in details]),
        "citation_validity": good / total if total else None,
        "quotes_in_answers": total,
        "citation_support": mean([d["cites_gold"] for d in replied_yes]) if total else None,
        "correct_given_evidence_retrieved": mean(
            [d["correct"] for d in yes if d["evidence_retrieved"]]
        ),
        "mean_input_tokens": tokens_in / len(rows),
        "mean_output_tokens": tokens_out / len(rows),
        "median_latency_s": sorted(latency)[len(latency) // 2],
        "details": details,
    }


def style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_retrieval(configs: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    test = [c for c in configs if c["split"] == "test"]
    for offset, (strategy, color) in enumerate(
        (("fixed", GREY), ("structured", BLUE), ("contextual", ORANGE))
    ):
        for i, mode in enumerate(("dense", "bm25", "hybrid")):
            c = next(c for c in test if (c["chunking"], c["retrieval"]) == (strategy, mode))
            value, (low, high) = c["recall@5"], c["recall@5_ci95"]
            ax.bar(i + (offset - 1) * 0.26, value, 0.24, color=color,
                   label=strategy if i == 0 else None)  # fmt: skip
            ax.errorbar(i + (offset - 1) * 0.26, value, [[value - low], [high - value]],
                        color=INK, capsize=3, linewidth=1)  # fmt: skip
    ax.set_xticks(range(3), ["dense", "BM25", "hybrid"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall@5")
    style(ax, "Retrieval recall, 30 test questions (bars: 95% Wilson interval)")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(ASSETS / "retrieval_recall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(table: dict[str, dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    # Quote enforcement and the gate change no decision on the test split, so they are omitted.
    names = [
        "closed book",
        "fixed k5 + quotes",
        "structured k5 + quotes",
        "structured k10 + quotes",
    ]
    for key, color, shift, label in (
        ("answer_correctness", BLUE, -0.2, "correct on answerable (n=30)"),
        ("abstention_on_unanswerable", ORANGE, 0.2, "abstains on unanswerable (n=15)"),
    ):
        values = [table[n][key] for n in names]
        bars = ax.bar(
            [i + shift for i in range(len(names))], values, 0.38, color=color, label=label
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(range(len(names)), [n.removesuffix(" + quotes") for n in names], fontsize=9)
    ax.set_ylim(0, 1.12)
    style(ax, "Answering versus abstaining")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.savefig(ASSETS / "answer_abstain.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    gate = calibrate()
    t = gate["threshold"]
    runs = {n: load_run("test", n)[1] for n in
            ("closed-book", "fixed-k5", "structured-k5", "structured-k10")}  # fmt: skip
    structured, fixed = chunks_for("structured"), chunks_for("fixed")
    table = {
        "closed book": score(runs["closed-book"], structured, -1, False),
        "fixed k5": score(runs["fixed-k5"], fixed, -1, False),
        "fixed k5 + quotes": score(runs["fixed-k5"], fixed, -1, True),
        "structured k5": score(runs["structured-k5"], structured, -1, False),
        "structured k5 + quotes": score(runs["structured-k5"], structured, -1, True),
        "structured k5 + quotes + gate": score(runs["structured-k5"], structured, t, True),
        "structured k10 + quotes": score(runs["structured-k10"], structured, -1, True),
        "structured k10 + quotes + gate": score(runs["structured-k10"], structured, t, True),
    }
    meta = load_run("test", "structured-k5")[0]
    write_json(RESULTS / "summary.json", {"provenance": meta, "gate": gate, "policies": table})
    retrieval = json.loads((RESULTS / "retrieval.json").read_text())["configs"]
    plot_retrieval(retrieval)
    plot_tradeoff(table)

    def cell(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    columns = (
        ("answer_correctness", "Correct"), ("coverage", "Answered"),
        ("precision_when_answering", "Precision"),
        ("abstention_on_unanswerable", "Abstains (unans.)"),
        ("citation_validity", "Quote validity"), ("citation_support", "Cites gold"),
    )  # fmt: skip
    lines = [
        "# Generated tables", "",
        f"Model: `{meta['model']}`. Gate threshold from dev: {t:.2f}.", "",
        "| Configuration | " + " | ".join(h for _, h in columns) + " | Tokens in | Median s |",
        "|---|" + "---|" * (len(columns) + 2),
    ]  # fmt: skip
    for name, s in table.items():
        lines.append(
            f"| {name} | " + " | ".join(cell(s[k]) for k, _ in columns)
            + f" | {s['mean_input_tokens']:.0f} | {s['median_latency_s']:.1f} |"
        )  # fmt: skip
    lines += ["", "| Chunking | Retrieval | R@1 | R@3 | R@5 | R@10 | MRR@10 | R@3000 chars |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in retrieval:
        if c["split"] == "test":
            keys = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "recall@3000chars")
            lines.append(f"| {c['chunking']} | {c['retrieval']} | "
                         + " | ".join(f"{c[k]:.2f}" for k in keys) + " |")  # fmt: skip
    (ROOT / "evaluation/reports/tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
