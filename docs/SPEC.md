# Specification

**Target user.** An engineer who needs quick, checkable answers from a fixed documentation set, and who must be able to tell when the documents do not answer the question.

**Problem.** Language models answer confidently from memory. An assistant over documentation is useful only if its answers come from the documents and say so when they cannot.

## Functional requirements

1. Index a document collection with at least two chunking strategies.
2. Retrieve passages with dense, keyword and hybrid search.
3. Answer from retrieved passages only, with citations that can be checked against the source.
4. Return "insufficient evidence" with a reason when retrieval or the model finds no support.
5. Offer an HTTP API, a command line and a demonstration UI that show citations, passages, latency and configuration.

## Non-functional requirements

- Runs on a laptop without paid services. The model provider is configurable, and model ids are never hard-coded.
- Limits on tokens, model calls, time and retries, all configurable.
- Offline tests with a mock model. CI never calls a model.
- No secrets in the repository. Logs contain no question text.

## Acceptance criteria

- At least 20 licensed documents (34 are used) and at least 30 frozen questions (45 test, 18 development), including unanswerable ones.
- Retrieval evaluated separately from generation, with Recall@k and MRR.
- Generation evaluated with a real model against a closed-book baseline, reporting correctness, abstention, citation validity, citation support, latency and tokens.
- Raw results, tables, plots and a report on incorrect retrieval, unsupported answers and tradeoffs.
- `make check` passes with at least 85% coverage.

## Evaluation methodology

See the README and [evaluation/REPORT.md](../evaluation/REPORT.md). All tuning uses the development split. The test split is used once per final configuration.

## Risks

| Risk | Mitigation |
|---|---|
| Labels written by the system's author favour it | Grouped evidence spans; labels reviewed independently; revisions disclosed |
| Small test set | Wilson intervals reported; no claims about differences inside them |
| Prompt injection through documents | Escaped passage tags; instructions inside passages are ignored; first JSON object only |
| Valid quotes for an unsupported claim | Measured and reported (u12); an entailment check is future work |
