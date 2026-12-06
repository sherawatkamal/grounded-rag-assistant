import pytest

from grounded_rag.llm import LLMError, LLMRefusal
from grounded_rag.pipeline import INSUFFICIENT

QUESTION = "What is the default backoffLimit?"


def reply(quote: str, sufficient: bool = True) -> dict:
    return {
        "sufficient": sufficient,
        "answer": "It is 6." if sufficient else "",
        "citations": [{"source": 1, "quote": quote}] if quote else [],
    }


def test_answer_with_verified_citation(assistant):
    answer = assistant(
        reply("backoffLimit is set by default to 6"),
        price_input_per_mtok=1.0,
        price_output_per_mtok=10.0,
    ).ask(QUESTION)
    assert (answer.status, answer.answer) == ("answered", "It is 6.")
    assert answer.citations[0].url == "https://example.test/job/"
    assert answer.usage.estimated_cost_usd == pytest.approx(200 / 1e6)


def test_fabricated_quote_is_withheld_only_under_enforcement(assistant):
    fabricated = reply("backoffLimit is set by default to 9")
    strict = assistant(fabricated).ask(QUESTION)
    assert (strict.reason, strict.answer) == ("no_verified_citation", INSUFFICIENT)
    assert strict.rejected_citations[0].reason == "quote_not_found"
    loose = assistant(fabricated, enforce_citations=False).ask(QUESTION)
    assert (loose.status, loose.citations) == ("answered", [])


def test_model_abstention(assistant):
    assert assistant(reply("", sufficient=False)).ask(QUESTION).reason == "model_abstained"


def test_low_similarity_gate_spends_no_tokens(assistant):
    subject = assistant(min_similarity=0.99)
    answer = subject.ask("How do I bake bread?")
    assert answer.reason == "low_retrieval_similarity"
    assert answer.usage.model_calls == 0


def test_no_hits_spends_no_tokens(assistant):
    answer = assistant(retrieval_mode="bm25", min_similarity=-1).ask("zzz qqq")
    assert (answer.reason, answer.usage.model_calls) == ("low_retrieval_similarity", 0)


def test_one_repair_attempt_then_give_up(assistant):
    repaired = assistant("oops", reply("is set by default to 6"), min_similarity=-1).ask(QUESTION)
    assert (repaired.status, repaired.usage.model_calls) == ("answered", 2)
    assert repaired.usage.input_tokens == 200
    failed = assistant("oops", "oops again").ask(QUESTION)
    assert (failed.reason, failed.usage.model_calls) == ("malformed_output", 2)


def test_refusal_is_reported_and_outage_propagates(assistant):
    assert assistant(LLMRefusal("no")).ask(QUESTION).reason == "model_refused"
    with pytest.raises(LLMError):
        assistant(LLMError("down")).ask(QUESTION)


def test_blank_question(assistant):
    with pytest.raises(ValueError, match="empty"):
        assistant().ask("   ")
