"""Command line: ``grounded-rag ask "..."`` and ``grounded-rag serve``."""

from __future__ import annotations

import argparse
import sys

from grounded_rag.config import Settings
from grounded_rag.llm import LLMError
from grounded_rag.pipeline import Assistant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grounded-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full response")
    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("grounded_rag.api:create_app", factory=True, host=args.host, port=args.port)
        return 0
    try:
        answer = Assistant.from_settings(Settings()).ask(args.question)
    except (LLMError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(answer.model_dump_json(indent=2))
        return 0
    print(f"{answer.answer}\n")
    for i, c in enumerate(answer.citations, start=1):
        print(f'[{i}] {c.title} > {c.section}\n    "{" ".join(c.quote.split())}"\n    {c.url}')
    seconds = answer.retrieval_s + answer.generation_s
    print(f"\n{answer.reason} | {answer.model} | {seconds:.2f}s | {answer.usage.input_tokens} in")
    return 0
