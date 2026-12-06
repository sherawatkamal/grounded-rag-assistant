# Design decisions

**Verbatim quotes instead of passage numbers.** A passage number cannot be checked: the passage may not say what the answer claims. A quote can be located in the text. The cost is that the model must copy exactly; small formatting differences (case, whitespace, Markdown marks, curly quotes) are normalised. Quotes under 12 characters are rejected, because short strings occur by chance.

**Token-boundary matching.** See the README: substring matching verified "encrypted by default" against "unencrypted by default".

**Policy as a pure function.** `decide(draft, citations, similarity, settings)` has no side effects. Recorded drafts can be replayed under different gates and enforcement settings, so the comparison holds the model's output fixed. Without this, each policy would need its own model run and would differ by sampling noise as well.

**Grouped evidence labels.** Questions that need two facts list two evidence groups; retrieval counts only if every group is hit. An earlier version counted any hit, which overstated recall on multi-part questions.

**A recall budget in characters.** Fixed and structured chunks differ in size, so Recall@5 compares different amounts of text. Recall within 3,000 characters compares equal budgets.

**Hybrid retrieval with RRF, no learned weights.** Rank fusion needs no score calibration between BM25 and cosine and has one constant. With 18 development questions, fitting weights would overfit.

**The similarity gate defaults to off.** The development split suggests 0.46, the highest value that rejects no answerable development question. That rests on 10 answerable questions. On test it changed no decision, so it is documented but not on by default.

**Local model.** No paid API calls were authorised. A 4-bit 8B model is weaker than hosted models, which makes failures easier to observe. The results describe this model only.

**Raw draft hidden from the API.** If the policy withholds an answer, returning the draft would make the policy decorative.
