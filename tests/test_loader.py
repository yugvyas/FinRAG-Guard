from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from finrag.cli import main
from finrag.ingest.loader import (
    format_stats,
    load_corpus,
    read_chunks_jsonl,
    read_meta,
    write_chunks_jsonl,
)

ITEM_7_AND_8 = (
    "Item 7. Management's Discussion and Analysis\n" + "Revenue grew 4% to $10 million. " * 10
    + "\nItem 8. Financial Statements\n" + "Net income was $1 million in 2024. " * 10
)  # fmt: skip


def test_sample_corpus_loads_with_items_7_and_8(sample_dir: Path) -> None:
    corpus = load_corpus(sample_dir)
    assert [st.doc_id for st in corpus.stats] == ["BLFN_FY2024_10-K", "NWRB_FY2024_10-K"]
    for st in corpus.stats:
        assert st.missing_required == []
        assert st.table_chunks >= 2
        assert st.chunks == sum(st.chunks_per_item.values())
    assert len(corpus.chunks) == sum(st.chunks for st in corpus.stats)


def test_meta_falls_back_to_file_name(tmp_path: Path) -> None:
    path = tmp_path / "brk.b_FY2023_10-K.htm"
    path.write_text("<p>x</p>")
    meta = read_meta(path)
    assert (meta.ticker, meta.company, meta.fiscal_year, meta.doc_id) == (
        "BRK.B",
        "BRK.B",
        2023,
        "BRK.B_FY2023_10-K",
    )


def test_meta_requires_sidecar_or_conventional_name(tmp_path: Path) -> None:
    path = tmp_path / "annual-report.htm"
    path.write_text("<p>x</p>")
    with pytest.raises(ValueError, match="sidecar"):
        read_meta(path)


def test_text_filings_are_supported(tmp_path: Path) -> None:
    (tmp_path / "FIXT_FY2024_10-K.txt").write_text(ITEM_7_AND_8)
    corpus = load_corpus(tmp_path)
    assert corpus.stats[0].sections == ["7", "8"]


def test_empty_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


def test_chunks_round_trip_through_jsonl(sample_dir: Path, tmp_path: Path) -> None:
    chunks = load_corpus(sample_dir).chunks
    out = tmp_path / "nested" / "chunks.jsonl"
    write_chunks_jsonl(chunks, out)
    assert read_chunks_jsonl(out) == chunks


def test_format_stats_has_per_item_columns_and_total(sample_dir: Path) -> None:
    table = format_stats(load_corpus(sample_dir).stats)
    header = table.splitlines()[0].split()
    assert header[:3] == ["doc_id", "chunks", "tables"]
    assert header.index("1A") < header.index("7") < header.index("7A") < header.index("8")
    assert table.splitlines()[-1].startswith("TOTAL (2 filings)")


def test_cli_ingest_writes_chunks(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "chunks.jsonl"
    assert main(["ingest", str(sample_dir), "--out", str(out)]) == 0
    assert out.exists()
    printed = capsys.readouterr().out
    assert "NWRB_FY2024_10-K" in printed
    assert f"to {out}" in printed


def test_cli_strict_fails_when_item_8_is_missing(sample_dir: Path, tmp_path: Path) -> None:
    folder = tmp_path / "filings"
    folder.mkdir()
    shutil.copy(sample_dir / "NWRB_FY2024_10-K.htm", folder)
    shutil.copy(sample_dir / "NWRB_FY2024_10-K.meta.json", folder)
    (folder / "FIXT_FY2024_10-K.txt").write_text(ITEM_7_AND_8.split("Item 8.")[0])
    out = tmp_path / "chunks.jsonl"
    assert main(["ingest", str(folder), "--out", str(out)]) == 0
    assert main(["ingest", str(folder), "--out", str(out), "--strict"]) == 1
