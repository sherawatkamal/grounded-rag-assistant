# Grounded RAG Assistant

A question-answering service over 34 pages of the Kubernetes documentation. It answers only from retrieved passages, checks every quoted citation against the source text, and says "insufficient evidence" when the documents do not answer the question. Retrieval and generation are evaluated separately on a frozen set of 45 test questions, 15 of them deliberately unanswerable.

![Answering versus abstaining](assets/answer_abstain.png)

## Problem

Retrieval-augmented assistants fail quietly. They answer from the model's memory when retrieval misses, cite passages that do not say what the answer claims, and rarely admit that the documents are silent. This project measures those failures instead of assuming them away:

- Does retrieval find the evidence? This is measured without any model.
- When the evidence is there, is the answer right, and is every citation a real quote?
- When the evidence is not there, does the system abstain?

## Key contributions

- **Three chunking strategies** (fixed-size, heading-aware "structured", and structured with a document and section prefix) crossed with **three retrievers**: dense (FAISS with MiniLM), BM25 and reciprocal rank fusion. All nine combinations are evaluated on retrieval alone.
- **Quote verification.** The model must return JSON with verbatim quotes. Code locates each quote in the retrieved text on token boundaries and stores its character offsets. A quote that cannot be found is rejected and reported.
- **An explicit answer policy** in one pure function, `decide()`: abstain on low similarity, malformed output, the model's own "insufficient" verdict, or no verified quote. Because it is pure, recorded model drafts can be replayed under other policies without new model calls.
- **A reproducible evaluation**: frozen and checksummed datasets, raw model outputs kept in `evaluation/results/generation/`, and every number and plot recomputed by `evaluation/scripts/report.py`.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[Retriever<br/>dense / BM25 / hybrid]
    I[(Chunk index<br/>FAISS + BM25)] --> R
    R -->|top-k passages| G{Similarity gate}
    G -->|below threshold| X[Insufficient evidence]
    G --> P[Prompt with escaped<br/>passage tags]
    P --> L[LLM provider<br/>local / Anthropic / mock]
    L -->|JSON draft| V[Quote verification]
    V --> D{decide}
    D -->|answered| A[Answer + verified citations]
    D -->|abstain| X
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the components and data flow.

## Technology and why

| Choice | Why |
|---|---|
| Python 3.12, uv | A locked, reproducible environment; `uv sync --locked` in CI. |
| FastAPI + Pydantic | Typed request and response models. The same `Answer` model serves the API, CLI and UI. |
| FAISS (flat inner product) | Exact search. With about 1,000 chunks an approximate index would add error and no useful speed. |
| sentence-transformers `all-MiniLM-L6-v2` | Small, CPU-friendly and runs locally. Its 256-token limit truncates long chunks, which is measured below. |
| Own BM25 and reciprocal rank fusion | About 60 lines, with no extra service, and easy to inspect in tests. |
| Llama 3.1 8B Instruct, 4-bit MLX, served locally | A real model with no API cost. Results are for this model only. |
| Streamlit | A demonstration UI in one file. It shows citations, passages and the decision reason. |

## Install

```bash
uv sync --all-extras                # Python 3.12; installs torch for the local embedder
```

The corpus is committed under `data/corpus/` with its license notice. Nothing else needs downloading, except the MiniLM embedder on first use (about 90 MB).

## Configuration

Copy `.env.example` to `.env`. Every setting is an environment variable with the prefix `RAG_`.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LLM_PROVIDER` | `mock` | `openai-compatible`, `anthropic` or `mock` (no model; copies text by word overlap) |
| `RAG_LLM_MODEL` | none | Model id. Required for real providers and never hard-coded. |
| `RAG_LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | Any server with `/chat/completions` (MLX, Ollama, vLLM) |
| `RAG_CHUNK_STRATEGY` | `structured` | `fixed`, `structured` or `contextual` |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `dense`, `bm25` or `hybrid` |
| `RAG_TOP_K` | `5` | Passages given to the model |
| `RAG_MIN_SIMILARITY` | `0.0` | Abstain before calling the model if the best cosine is lower. The development set suggests 0.46; see the results. |
| `RAG_ENFORCE_CITATIONS` | `true` | Withhold answers without a verified quote |
| `RAG_MAX_TOKENS`, `RAG_TIMEOUT_S`, `RAG_MAX_RETRIES`, `RAG_MAX_MODEL_CALLS` | | Limits per request and per process |
| `RAG_PRICE_INPUT_PER_MTOK`, `RAG_PRICE_OUTPUT_PER_MTOK` | unset | If set, responses include an estimated cost |

The Anthropic adapter uses the official SDK with structured JSON output. It is covered by tests with a stubbed client only; it was **not** run against the live API.

## Quick start

```bash
make check                                       # ruff, format, mypy, pytest (no model needed)
uv run grounded-rag ask "What does a liveness probe do?"            # mock provider
RAG_LLM_PROVIDER=openai-compatible RAG_LLM_MODEL=<model> uv run grounded-rag ask "..."
```

## Demo

```bash
make serve   # API on http://127.0.0.1:8000, docs at /docs
make ui      # Streamlit; uses the same RAG_* settings
```

The UI shows the answer, numbered citations linking to the source pages, the retrieved passages with verified quotes highlighted, the decision reason ("insufficient evidence" and why), latency and token counts. A sidebar switches chunking, retrieval mode, top-k, the similarity gate and quote enforcement. With the mock provider it shows a warning that no model is answering.

![UI screenshot](assets/ui.png)

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/info` | Model, chunking, retrieval and limits in use |
| POST | `/ask` | `{"question": "..."}` → `Answer`: status, reason, answer, verified and rejected citations, passages, similarity, usage, timings |
| POST | `/retrieve` | Retrieval only, with scores |

The model's raw draft is not returned by `/ask`, so a withheld answer cannot be read through the API.

## Evaluation methodology

- **Corpus**: 34 Kubernetes documentation pages (CC BY 4.0) at a pinned commit; see `data/corpus/NOTICE.md`.
- **Datasets**, frozen with SHA-256 checksums: a development split (10 answerable, 8 unanswerable) used for all tuning, and a test split (30 answerable, 15 unanswerable) used only for final numbers. Each answerable question lists the evidence spans, grouped so that a question needing two facts needs both, plus required facts as patterns. Unanswerable questions are on-topic but not covered by the pages.
- **Retrieval** (deterministic): Recall@k (a question counts only when all evidence groups are retrieved), MRR@10, and recall within a 3,000-character budget, which compares chunkers of different sizes fairly.
- **Generation** (real model, temperature 0): one recorded run per configuration. Policies (quote enforcement, similarity gate) are replayed on identical drafts. Metrics: correctness on answerable questions (all required facts present; deterministic patterns, checked by hand), abstention on unanswerable questions, quote validity, whether answers cite the gold evidence, tokens and latency. Intervals are 95% Wilson intervals.
- **Baselines**: closed-book (same model, no passages) and fixed-size chunking.
- **Cost**: the model ran locally, so there is no API cost. Token counts are reported so a cost can be computed for any priced model.

Commands: `make eval-retrieval`, `make eval-generation` (about 200 model calls), `make report`. The full discussion is in [evaluation/REPORT.md](evaluation/REPORT.md).

## Results

All numbers below come from `evaluation/results/` and are regenerated by `make report`.

**Retrieval** (deterministic, test split, n=30):

| Chunking | Retrieval | Recall@5 | MRR@10 | Recall within 3,000 chars |
|---|---|---|---|---|
| fixed | BM25 | 0.93 | 0.59 | 0.70 |
| fixed | hybrid | 0.87 | 0.68 | 0.73 |
| structured | hybrid | 0.90 | 0.72 | 0.83 |
| structured | dense | 0.77 | 0.68 | 0.70 |
| contextual | hybrid | 0.83 | 0.74 | 0.80 |

Structured hybrid was chosen on the development split (Recall@5 0.90, MRR 0.86). On test, the differences between the top configurations are smaller than the 95% intervals (about ±0.15 at n=30).

**Generation** (real model: `llama-3.1-8b-instruct-4bit`, test split):

| Configuration | Correct (n=30) | 95% interval | Abstains on unanswerable (n=15) | Quote validity | Mean input tokens | Median latency |
|---|---|---|---|---|---|---|
| Closed book (baseline) | 0.47 | 0.30–0.64 | 0.07 | n/a | 98 | 1.9 s |
| Fixed chunks, k=5 | 0.80 | 0.63–0.90 | 0.93 | 1.00 | 1,438 | 7.1 s |
| Structured, k=5 | 0.83 | 0.66–0.93 | 0.93 | 0.98 | 1,144 | 5.7 s |
| Structured, k=10 | 0.87 | 0.70–0.95 | 1.00 | 1.00 | 2,018 | 9.6 s |

What the numbers support:

- **Retrieval matters most.** Without passages the model answered 29 of 30 answerable questions but only 14 correctly, and abstained on 1 of 15 unanswerable ones. With passages, correctness rose by 33–40 points and abstention to 0.93–1.00.
- **Structured chunks use 20% fewer input tokens** than fixed chunks at the same k, with similar accuracy. The accuracy difference is within noise.
- **Quote enforcement and the similarity gate changed no decision on the test split.** The model's quotes were valid 98–100% of the time, and it abstained by itself on 14 of 15 unanswerable questions. The gate, at the development-calibrated threshold of 0.46, skipped the model for 3 unanswerable questions, which saved tokens but changed no outcome. It stays at 0.0 by default because 10 development questions are too few to set it with confidence.
- **A valid quote does not make an answer supported.** See known failures.

## Engineering decisions

Details in [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md). In short: quotes instead of passage numbers, because a quote can be checked; policy as a pure function, so experiments replay recorded drafts; and grouped evidence labels, so multi-part questions are not counted as retrieved when one part is found.

**One real problem and its fix.** Quote verification first used substring matching. An independent review showed that a quote such as "encrypted by default" verified against a passage saying "unencrypted by default", so a citation could support the opposite claim. Matching now requires token boundaries on both ends after whitespace and quote normalisation (`locate_quote` in `grounding.py`), with tests for both cases.

## Known failures

From the structured k=5 run (details in `evaluation/results/summary.json`):

- **Supported quotes, unsupported claim (u12).** Asked for the default CoreDNS resource requests "in production clusters", which the pages do not state, the model answered "260m CPU and 100Mi memory". It quoted two lines that really are in the corpus, but they come from sample `kubectl describe node` output, not a stated default. Quote verification passes, so this answer was returned. Checking quotes proves provenance, not entailment.
- **Incomplete answers (t05, t14, t18).** The answers were on topic but missed a required fact: the 5-minute default stabilisation window, the value `WaitForFirstConsumer`, and that sidecars are declared as init containers.
- **Retrieval misses (t04, t19).** The evidence was not retrieved and the model correctly abstained. With k=10 one of them was retrieved but the model still abstained.

## Security

- Retrieved text is untrusted. Passages are wrapped in tags with escaped attributes and contents, and the system prompt says to ignore instructions inside them. A heading containing `>` once broke the tag structure; this is now escaped and tested.
- Only the first JSON object of a reply is parsed, so text after it cannot add citations.
- The UI renders model and document text as escaped text, so it cannot inject links, images or HTML.
- Logs are JSON and contain no question text. API keys are read from the environment as secret strings and never logged.

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md). The main ones: one model, one run per configuration, 30 answerable test questions (intervals of about ±0.15), labels written by the author of the system, and correctness judged by patterns rather than by people or a model judge.

## Future work

- An entailment check between each answer sentence and its quotes, which would catch u12.
- More questions, and repeated runs to measure sampling variance.
- A cross-encoder re-ranker, evaluated with the same harness.
- A live run of the Anthropic adapter once a key is available.

## References

- Kubernetes documentation, https://github.com/kubernetes/website (CC BY 4.0)
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, 2009
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009
- Reimers and Gurevych, *Sentence-BERT*, EMNLP 2019
- Wilson, *Probable inference, the law of succession, and statistical inference*, JASA 1927

## License

Code: MIT. Corpus: CC BY 4.0, © The Kubernetes Authors.
