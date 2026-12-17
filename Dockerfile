# syntax=docker/dockerfile:1
# Light image (default): API + UI, fully offline, no model downloads.
#   docker build -t finrag-guard .
# Full image: adds BGE embeddings, the cross-encoder re-ranker and DeBERTa NLI, with the models
# downloaded at build time so the container starts without network access.
#   docker build --build-arg EXTRAS=api,ui,ml -t finrag-guard:ml .
ARG PYTHON_VERSION=3.11

# --- build: install the package into a venv --------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder
ARG EXTRAS=api,ui
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/opt/models
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /src
COPY pyproject.toml README.md ./
COPY finrag ./finrag
# CPU-only torch wheels when the ml extra is in: the default ones bundle CUDA (several GB).
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[${EXTRAS}]"
RUN mkdir -p /opt/models && if echo ",${EXTRAS}," | grep -q ",ml,"; then \
      python -c "from finrag.config import Settings; \
from sentence_transformers import CrossEncoder, SentenceTransformer; \
s = Settings(); SentenceTransformer(s.embed_model); \
CrossEncoder(s.rerank_model); CrossEncoder(s.nli_model)"; \
    fi

# --- runtime: the venv, the sample filings and the UI script, as a non-root user ------------
FROM python:${PYTHON_VERSION}-slim AS runtime
RUN useradd --create-home --uid 1000 finrag
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models /opt/models
ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/models \
    PYTHONUNBUFFERED=1 \
    FINRAG_DATA_DIR=/app/data \
    FINRAG_SAMPLE_DIR=/app/data/sample \
    FINRAG_INDEX_DIR=/app/artifacts/index
WORKDIR /app
COPY data/sample ./data/sample
COPY app ./app
COPY .streamlit ./.streamlit
RUN mkdir -p artifacts && chown -R finrag:finrag /app
USER finrag
EXPOSE 8000 8501
# The API. With no index in /app/artifacts/index it indexes the sample filings at startup.
CMD ["uvicorn", "finrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
