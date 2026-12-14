PYTHON_VERSION ?= 3.11
VENV ?= .venv
PY := $(VENV)/bin/python
EXTRAS ?= dev,api,ui

.PHONY: install install-all test lint format eval smoke serve ui docker clean

$(PY):
	uv venv --python $(PYTHON_VERSION) $(VENV)

install: $(PY)  ## Core + API + UI + dev tools (offline, no model downloads)
	uv pip install --python $(PY) -e ".[$(EXTRAS)]"

install-all: EXTRAS = dev,api,ui,ml
install-all: install  ## Everything, including neural models

test:  ## Offline test suite
	FINRAG_LLM_PROVIDER=offline $(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

eval:  ## Regenerates every metric in the README (needs the real index: finrag ingest data/raw && finrag index)
	.venv/bin/python eval/retrieval_eval.py --update-readme
	.venv/bin/python eval/build_benchmark.py
	.venv/bin/python eval/run_eval.py --update-readme

smoke:  ## Eval smoke test on the sample filings: fails below the detector F1 floor (CI)
	$(PY) eval/smoke_eval.py

serve:  ## The API on http://localhost:8000 (docs at /docs)
	$(VENV)/bin/finrag serve --reload

ui:  ## The Streamlit UI on http://localhost:8501 (start `make serve` first)
	$(VENV)/bin/streamlit run app/streamlit_app.py

docker:  ## Build the light image and start api + ui on the sample filings
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache .coverage build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
