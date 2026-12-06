# Limitations

- **Small samples.** 30 answerable and 15 unanswerable test questions. 95% intervals are about ±0.15, so most differences between retrieval-augmented configurations are not significant.
- **One model, one run.** Llama 3.1 8B Instruct (4-bit, MLX) at temperature 0, one run per configuration. Other models will behave differently. Variation between runs was not measured.
- **Author-written labels.** The questions and evidence spans were written by the same process that built the system. After an independent review, the labels were revised (v2) at a point when retrieval results and part of the development and closed-book outputs had been seen. All generation runs were then discarded and recorded again with the final code and labels. The test split was not used for tuning, but this sequence is disclosed because it is a possible source of bias.
- **Pattern-based correctness.** An answer is correct if it contains every required fact pattern. Patterns were tested against correct and incorrect phrasings and the failures were read by hand, but a paraphrase could still be misgraded. No human or model judge rated the answers.
- **Quotes prove provenance, not support.** A valid quote can come from an example rather than a statement of fact (u12).
- **Embedding truncation.** MiniLM reads at most 256 tokens. 27% of fixed chunks and 6% of structured chunks are longer, so their ends are not embedded.
- **Not tested at scale.** One process, an in-memory index of about 1,000 chunks, no concurrency or load testing.
- **Anthropic adapter.** Tested only with a stubbed client.
