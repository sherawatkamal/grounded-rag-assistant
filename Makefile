UV ?= uv

.PHONY: install check test serve ui validate eval-retrieval eval-generation report

install:
	$(UV) sync --all-extras

check:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy
	$(UV) run pytest --cov --cov-fail-under=85
	$(UV) run python evaluation/scripts/validate_dataset.py

test:
	$(UV) run pytest

serve:
	$(UV) run grounded-rag serve

ui:
	$(UV) run streamlit run app/streamlit_app.py

eval-retrieval:
	$(UV) run python evaluation/scripts/run_retrieval.py

eval-generation: # needs RAG_LLM_PROVIDER and RAG_LLM_MODEL; calls a real model about 200 times
	$(UV) run python evaluation/scripts/run_generation.py

report:
	$(UV) run python evaluation/scripts/report.py
