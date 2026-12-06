# Evaluation report

All numbers come from files in `evaluation/results/` and are recomputed by `make report`. The model is `llama-3.1-8b-instruct-4bit` (real model, temperature 0). Retrieval metrics are deterministic.

## 1. Retrieval

Nine configurations on the test split (n=30 answerable questions). The full table is in `reports/tables.md`; the plot is `assets/retrieval_recall.png`.

- Structured hybrid was selected on the development split (Recall@5 0.90, MRR 0.86).
- On test, fixed BM25 has the highest Recall@5 (0.93) but the lowest MRR (0.59): it finds the evidence but ranks it lower. Under an equal 3,000-character budget, structured chunks lead (0.80–0.83 against 0.70–0.73 for fixed chunks), because fixed chunks spend their budget on text from neighbouring sections.
- Dense retrieval alone is weakest for every chunker (0.77–0.80). Part of this is truncation: MiniLM embeds at most 256 tokens, and 27% of fixed chunks exceed that.
- The differences between the top configurations are inside the 95% intervals.

### Incorrect retrieval

Two questions failed retrieval in the selected configuration:

- **t04**, the default HPA sync period. All five passages came from the right page, and two from the right section, but not the chunk containing "(and the default interval is 15 seconds)". The section is split into several chunks, and the sentence is inside a flag description. At k=10 it is still missed.
- **t19**, liveness probes on ephemeral containers. The words "liveness probe" pulled in five passages from the probe pages. The answer is in the ephemeral containers page, in a list of disallowed fields. At k=10 that page is retrieved, but the model still abstained.

In both cases the model abstained instead of guessing, which is the intended behaviour.

## 2. Generation

| Configuration | Correct | Answered | Precision when answering | Abstains (unanswerable) | Quote validity | Cites gold evidence | Input tokens | Median s |
|---|---|---|---|---|---|---|---|---|
| closed book | 0.47 | 0.97 | 0.33 | 0.07 | n/a | n/a | 98 | 1.9 |
| fixed k5 + quotes | 0.80 | 0.97 | 0.80 | 0.93 | 1.00 | 0.79 | 1,438 | 7.1 |
| structured k5 + quotes | 0.83 | 0.93 | 0.86 | 0.93 | 0.98 | 0.82 | 1,144 | 5.7 |
| structured k5 + quotes + gate | 0.83 | 0.93 | 0.86 | 0.93 | 0.98 | 0.82 | 1,058 | 5.7 |
| structured k10 + quotes | 0.87 | 0.93 | 0.93 | 1.00 | 1.00 | 0.82 | 2,018 | 9.6 |

"Precision when answering" counts every answer given, including answers to unanswerable questions, which are wrong by definition.

### Unsupported answers

- **u12** (unanswerable): the model answered "260m CPU and 100Mi memory" for the default CoreDNS requests in production. Both quotes exist, in sample `kubectl describe node` output. Quote verification cannot tell an example from a stated default. This was the only unanswerable question answered at k=5.
- **Closed book**: the model answered 14 of 15 unanswerable questions, and was right on only 14 of 29 answerable questions it attempted. Without retrieval this model rarely abstains.

### Incomplete answers

t05, t14 and t18 were answered from the right passages but left out a required fact (the 300-second default stabilisation window, the `WaitForFirstConsumer` value, and that sidecars are init containers). A human reader would call these partly correct. The metric counts them as wrong.

## 3. Tradeoffs

- **k=10 versus k=5**: 0.87 against 0.83 correct and 15/15 against 14/15 abstentions, for 76% more input tokens and 68% more latency. The accuracy gain is one question, inside the noise.
- **Structured versus fixed chunks**: similar accuracy with 20% fewer input tokens, because structured chunks follow section boundaries.
- **Quote enforcement**: with this model it removed nothing, because the model's quotes were valid 98–100% of the time. It is still worth keeping. It costs nothing, and the one invalid quote was rejected rather than shown.
- **Similarity gate**: saved model calls on 3 of 15 unanswerable test questions and changed no outcome. Its threshold rests on 10 development questions.

## 4. Threats to validity

See `docs/LIMITATIONS.md`, in particular the label revision after review and the use of patterns rather than human judgement.
