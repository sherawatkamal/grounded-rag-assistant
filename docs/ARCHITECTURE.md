# Architecture

```mermaid
flowchart TB
    subgraph Indexing
      C[data/corpus/*.md + manifest] --> L[corpus.load_corpus]
      L --> K[chunking: fixed / structured / contextual]
      K --> E[embeddings: MiniLM or hashing]
      E --> F[(FAISS flat IP)]
      K --> B[(BM25 postings)]
    end
    subgraph Answering
      Q[question] --> R[retrieval: dense, BM25, RRF hybrid]
      F --> R
      B --> R
      R --> P[grounding.build_prompt]
      P --> M[llm: OpenAI-compatible, Anthropic, Mock, Budgeted]
      M --> J[grounding.parse_draft: first JSON object]
      J --> V[grounding.verify_citations]
      V --> D[pipeline.decide]
      D --> A[Answer]
    end
    A --> API[api.py FastAPI] & CLI[cli.py] & UI[app/streamlit_app.py]
```

## Modules

| Module | Responsibility |
|---|---|
| `corpus.py` | Load Markdown pages and their manifest entries (title, URL, checksum). |
| `chunking.py` | Three strategies. Every chunk keeps its document id, section path and character offsets, so citations point into the original text. `structured` splits on headings and then by size; `contextual` adds a title and section prefix for embedding only. |
| `embeddings.py` | MiniLM through sentence-transformers, or a deterministic word-hashing embedder for tests. |
| `retrieval.py` | An exact FAISS inner-product index, a BM25 index, and reciprocal rank fusion (k=60). Hits carry both the fused score and the dense cosine, which the gate uses. |
| `grounding.py` | Prompt construction with escaped `<passage>` tags, draft parsing, quote location on token boundaries. |
| `llm.py` | Provider adapters behind one protocol, retries with backoff for 429 and 5xx, and a budget wrapper that counts calls and tokens. |
| `pipeline.py` | `Assistant.ask` and the pure `decide` policy. |
| `api.py`, `cli.py`, `logs.py` | Interfaces and JSON logging. |

## A request

1. The question is embedded and searched in both indexes, and the rankings are fused.
2. If the best dense cosine is below `min_similarity`, the answer is "insufficient evidence" without a model call.
3. Otherwise the top-k passages go into the prompt. The model must return `{"sufficient", "answer", "citations": [{"source", "quote"}]}`.
4. Each quote is searched first in the passage it names, then in the others. Found quotes become citations with exact offsets; the rest are reported as rejected.
5. `decide` returns `answered` or a reason to abstain. Only `answered` returns answer text.

## Evaluation data flow

`run_retrieval.py` scores all nine retrieval configurations without a model. `run_generation.py` records one model draft per question and configuration with the gate and enforcement switched off. `report.py` replays the policies on those drafts, so policies are compared on identical model outputs.
