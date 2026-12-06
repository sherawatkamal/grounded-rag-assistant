"""Evaluate retrieval alone: three chunkings by three retrievers. No language model involved."""

from __future__ import annotations

import time
from itertools import product

from common import RESULTS, ROOT, completion_rank, load_split, mean, provenance, wilson, write_json

from grounded_rag.config import Settings
from grounded_rag.corpus import load_corpus
from grounded_rag.embeddings import SentenceTransformerEmbedder
from grounded_rag.retrieval import Index

KS = (1, 3, 5, 10)
BUDGET = 3000  # characters of context, to compare strategies with different chunk lengths


def main() -> None:
    docs = load_corpus(ROOT / "data/corpus")
    embedder = SentenceTransformerEmbedder(Settings().embedding_model)
    limit = embedder.model.max_seq_length
    output = {"provenance": provenance(embedding_model=embedder.name), "configs": []}
    for split in ("dev", "test"):
        rows = [r for r in load_split(split) if r["answerable"]]
        for strategy, mode in product(
            ("fixed", "structured", "contextual"), ("dense", "bm25", "hybrid")
        ):
            settings = Settings(
                chunk_strategy=strategy, retrieval_mode=mode, index_dir=ROOT / "data/index"
            )
            index = Index.build(docs, settings, embedder)
            raw = []
            for row in rows:
                started = time.perf_counter()
                hits = index.search(row["question"], mode, 20).hits
                elapsed = time.perf_counter() - started
                regions = [(h.chunk.doc_id, h.chunk.start, h.chunk.end) for h in hits]
                rank = completion_rank(regions, row["spans"])
                used = sum(len(h.chunk.text) for h in hits[:rank]) if rank else 0
                raw.append(
                    {
                        "id": row["id"],
                        "kind": row["kind"],
                        "completion_rank": rank,
                        "hit_in_budget": rank is not None and used <= BUDGET,
                        "top5_chars": sum(len(h.chunk.text) for h in hits[:5]),
                        "latency_ms": elapsed * 1000,
                        "top_chunks": [h.chunk.chunk_id for h in hits[:5]],
                    }
                )
            ranks = [r["completion_rank"] for r in raw]
            reciprocal = [1 / r if r and r <= 10 else 0.0 for r in ranks]
            tokens = [
                len(t)
                for t in embedder.model.tokenizer(
                    [c.index_text for c in index.chunks], truncation=False
                )["input_ids"]
            ]
            output["configs"].append(
                {
                    "split": split,
                    "chunking": strategy,
                    "retrieval": mode,
                    "n": len(rows),
                    "chunks": len(index.chunks),
                    "truncated_chunk_rate": mean([t > limit for t in tokens]),
                    **{f"recall@{k}": mean([bool(r and r <= k) for r in ranks]) for k in KS},
                    "recall@5_ci95": wilson(sum(bool(r and r <= 5) for r in ranks), len(ranks)),
                    "mrr@10": mean(reciprocal),
                    "recall@3000chars": mean([r["hit_in_budget"] for r in raw]),
                    "mean_top5_chars": mean([r["top5_chars"] for r in raw]),
                    "median_latency_ms": sorted(r["latency_ms"] for r in raw)[len(raw) // 2],
                    "raw": raw,
                }
            )
    write_json(RESULTS / "retrieval.json", output)
    for c in output["configs"]:
        print(
            f"{c['split']:5}{c['chunking']:11}{c['retrieval']:7}"
            + "".join(f" R@{k}={c[f'recall@{k}']:.2f}" for k in KS)
            + f" MRR={c['mrr@10']:.3f} R@3000ch={c['recall@3000chars']:.2f}"
            f" chars={c['mean_top5_chars']:.0f} trunc={c['truncated_chunk_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
