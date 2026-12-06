import json
import logging

import pytest
from fastapi.testclient import TestClient

from grounded_rag.api import create_app
from grounded_rag.llm import BudgetExceeded, LLMError
from grounded_rag.logs import JsonFormatter

REPLY = {
    "sufficient": True,
    "answer": "6",
    "citations": [{"source": 1, "quote": "is set by default to 6"}],
}
QUESTION = {"question": "What is the default backoffLimit?"}


def test_endpoints(assistant):
    with TestClient(create_app(lambda: assistant(REPLY))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/info").json()["model"] == "scripted"
        body = client.post("/ask", json=QUESTION).json()
        assert body["status"] == "answered"
        assert "draft" not in body
        assert body["citations"][0]["doc_id"] == "job"
        found = client.post("/retrieve", json={**QUESTION, "mode": "bm25", "top_k": 1}).json()
        assert len(found["hits"]) == 1


@pytest.mark.parametrize("question", ["", "     ", "x" * 1001])
def test_invalid_questions_are_rejected(assistant, question):
    with TestClient(create_app(assistant)) as client:
        assert client.post("/ask", json={"question": question}).status_code == 422


@pytest.mark.parametrize(("error", "status"), [(LLMError("secret-host"), 502),
                                               (BudgetExceeded("x"), 429)])  # fmt: skip
def test_model_failures_do_not_leak_details(assistant, error, status):
    with TestClient(create_app(lambda: assistant(error))) as client:
        response = client.post("/ask", json=QUESTION)
    assert response.status_code == status
    assert "secret-host" not in response.text


def test_logs_are_json_and_omit_unknown_fields():
    record = logging.LogRecord("n", logging.INFO, "", 0, "msg", (), None)
    record.reason = "answered"
    record.question = "private"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["reason"] == "answered"
    assert "private" not in json.dumps(payload)
