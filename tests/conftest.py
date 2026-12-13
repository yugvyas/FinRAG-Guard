from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SAMPLE_DIR = ROOT / "data" / "sample"


@pytest.fixture
def edgar_fixture_html() -> str:
    return (FIXTURES / "edgar_fixture.html").read_text(encoding="utf-8")


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE_DIR
