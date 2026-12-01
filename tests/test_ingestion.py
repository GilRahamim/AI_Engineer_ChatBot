from __future__ import annotations

import json
import shutil

import nbformat
import pytest

from src.ingestion import pipeline
from src.ingestion.loaders import _truncate_output, load_notebook
from src.ingestion.manifest import load_manifest
from src.utils.config import PROJECT_ROOT
from src.utils.paths import normalize_key, source_key


# --- paths -------------------------------------------------------------------

def test_legacy_relative_and_absolute_keys_collapse():
    root = str(PROJECT_ROOT).replace("/", "\\")
    rel = "data\\docs\\Topic 1\\a.pdf"
    assert normalize_key(rel) == "data/docs/Topic 1/a.pdf"
    assert normalize_key(f"{root}\\{rel}") == "data/docs/Topic 1/a.pdf"


def test_source_key_same_for_relative_and_absolute_path():
    rel = "data/docs/x.pdf"
    assert source_key(rel) == source_key(PROJECT_ROOT / rel) == rel


def test_source_key_outside_root_stays_absolute(tmp_path):
    assert source_key(tmp_path / "x.pdf") == (tmp_path / "x.pdf").as_posix()


# --- manifest ----------------------------------------------------------------

def test_load_manifest_merges_legacy_duplicate_keys(cfg):
    root = str(PROJECT_ROOT)
    record = {"hash": "h", "ingested_at": "t", "chunk_count": 3}
    cfg.paths.manifest.write_text(json.dumps({"files": {
        "data\\docs\\a.pdf": record,
        f"{root}/data/docs/a.pdf": record,
        "data\\docs\\b.pdf": {**record, "hash": "h2"},
    }}))
    manifest = load_manifest()
    assert set(manifest.files) == {"data/docs/a.pdf", "data/docs/b.pdf"}
    assert manifest.legacy_duplicates == 1


def test_status_new_unchanged_changed(cfg):
    manifest = load_manifest()
    assert manifest.status("k", "h") == "new"
    manifest.record("k", "h", chunk_count=2)
    assert manifest.status("k", "h") == "unchanged"
    assert manifest.status("k", "other") == "changed"
    manifest.record("dup", "h", chunk_count=0, duplicate_of="k")
    assert manifest.status("dup", "other") == "new"  # owns no chunks
    assert manifest.find_by_hash("h") == "k"


# --- notebook loader ---------------------------------------------------------

def test_truncate_output_keeps_head_and_tail():
    text = "\n".join(f"epoch {i}" for i in range(1000))
    out = _truncate_output(text, max_lines=4, max_chars=10_000).splitlines()
    assert out == ["epoch 0", "epoch 1", "... [996 lines omitted] ...", "epoch 998", "epoch 999"]


def test_truncate_output_caps_chars_and_leaves_short_output_alone():
    assert _truncate_output("short", 20, 2000) == "short"
    out = _truncate_output("x" * 5000, 20, 100)
    assert out.startswith("x" * 100) and out.endswith("[output truncated]")


def test_load_notebook_truncates_logs_and_strips_inline_images(cfg, tmp_path):
    cfg.ingestion.notebook_output_max_lines = 4
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell('Perceptron <img src="data:image/png;base64,iVBORw0KGgo=="> rule'),
        nbformat.v4.new_code_cell(
            "train()",
            outputs=[nbformat.v4.new_output("stream", name="stdout",
                                            text="\n".join(f"loss {i}" for i in range(500)))],
        ),
    ]
    path = tmp_path / "nb.ipynb"
    nbformat.write(nb, str(path))

    doc = load_notebook(path)
    assert "base64" not in doc.content
    assert "[embedded image]\"> rule" in doc.content
    assert "loss 0" in doc.content and "loss 499" in doc.content
    assert "loss 250" not in doc.content
    assert doc.source == path.as_posix()


# --- pipeline ----------------------------------------------------------------

class _FakeEmbedder:
    def embed(self, texts):
        return [[0.0] for _ in texts]


class _FakeStore:
    added: list = []

    def __init__(self):
        pass

    def add(self, chunks, embeddings=None):
        _FakeStore.added.extend(c.source for c in chunks)

    def reset(self):
        _FakeStore.added.clear()

    def build(self):
        pass


@pytest.fixture
def fake_pipeline(cfg, monkeypatch):
    _FakeStore.added = []
    monkeypatch.setattr(pipeline, "get_embedder", lambda: _FakeEmbedder())
    monkeypatch.setattr(pipeline, "DenseRetriever", _FakeStore)
    monkeypatch.setattr(pipeline, "SparseRetriever", _FakeStore)
    cfg.ingestion.min_chunk_size = 1
    cfg.paths.docs.mkdir()
    return cfg


def _write_nb(path, text):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(text)]
    nbformat.write(nb, str(path))


def test_identical_files_are_ingested_once(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "a.ipynb", "same content")
    shutil.copy(docs / "a.ipynb", docs / "Copy of a.ipynb")

    pipeline.ingest_files(pipeline.scan_docs(docs, [".ipynb"]))

    manifest = load_manifest()
    # Which copy is ingested first depends on the platform's path sort order
    # (WindowsPath sorts case-insensitively), so only the pairing is checked.
    a, copy = source_key(docs / "a.ipynb"), source_key(docs / "Copy of a.ipynb")
    dups = {k: r for k, r in manifest.files.items() if r.duplicate_of}
    assert len(dups) == 1
    (dup_key, dup), = dups.items()
    assert {dup_key, dup.duplicate_of} == {a, copy}
    assert dup.chunk_count == 0
    # one store instance for dense + one for sparse, one file each
    assert len(_FakeStore.added) == 2


def test_rerun_skips_unchanged_and_refuses_changed(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "a.ipynb", "v1")
    pipeline.ingest_files([docs / "a.ipynb"])
    _FakeStore.added.clear()

    assert pipeline.ingest_files([docs / "a.ipynb"]).new_chunks == 0
    _write_nb(docs / "a.ipynb", "v2 — edited")
    assert pipeline.ingest_files([docs / "a.ipynb"]).new_chunks == 0
    assert _FakeStore.added == []


# --- skipped-files report ----------------------------------------------------

def _skipped(report):
    return {s.key.rsplit("/", 1)[-1]: s for s in report.skipped}


def test_report_lists_files_that_fail_to_load(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "good.ipynb", "real content")
    (docs / "broken.ipynb").write_text("{ this is not json", encoding="utf-8")

    report = pipeline.ingest_files(pipeline.scan_docs(docs, [".ipynb"]))

    assert report.ingested == 1
    skipped = _skipped(report)
    assert set(skipped) == {"broken.ipynb"}
    assert skipped["broken.ipynb"].reason == "load_failed"
    assert skipped["broken.ipynb"].detail  # carries the error, not just a flag


def test_report_lists_files_that_produce_no_chunks(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "empty.ipynb", "")

    report = pipeline.ingest_files([docs / "empty.ipynb"])

    assert report.ingested == 0
    assert _skipped(report)["empty.ipynb"].reason == "no_chunks"


def test_report_lists_changed_files_and_counts_unchanged_separately(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "a.ipynb", "v1")
    _write_nb(docs / "b.ipynb", "other")
    pipeline.ingest_files([docs / "a.ipynb", docs / "b.ipynb"])
    _write_nb(docs / "a.ipynb", "v2 — edited")

    report = pipeline.ingest_files([docs / "a.ipynb", docs / "b.ipynb"])

    assert _skipped(report)["a.ipynb"].reason == "changed"
    assert "b.ipynb" not in _skipped(report)
    assert report.unchanged == 1


def test_report_records_identical_copies_without_calling_them_skipped(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "a.ipynb", "same content")
    shutil.copy(docs / "a.ipynb", docs / "Copy of a.ipynb")

    report = pipeline.ingest_files(pipeline.scan_docs(docs, [".ipynb"]))

    assert report.skipped == []
    assert len(report.duplicates) == 1
    assert report.ingested == 1


def test_clean_run_has_no_summary_text(fake_pipeline):
    docs = fake_pipeline.paths.docs
    _write_nb(docs / "a.ipynb", "fine")

    report = pipeline.ingest_files([docs / "a.ipynb"])

    assert report.skipped == []
    assert report.format_summary() == ""


def test_summary_groups_failures_by_error_and_says_what_to_do():
    from src.ingestion.report import DuplicateFile, IngestionReport, SkippedFile

    err = "ModuleNotFoundError: No module named 'easyocr'"
    report = IngestionReport(
        skipped=[
            *[SkippedFile(key=f"data/docs/deck{i}.pdf", reason="load_failed", detail=err) for i in range(12)],
            SkippedFile(key="data/docs/other.pdf", reason="load_failed", detail="ValueError: bad"),
            SkippedFile(key="data/docs/edited.pdf", reason="changed"),
            SkippedFile(key="data/docs/empty.ipynb", reason="no_chunks"),
        ],
        duplicates=[DuplicateFile(key="data/docs/copy.pdf", original="data/docs/a.pdf")],
    )

    text = report.format_summary()

    assert "15 file(s) were NOT indexed" in text
    assert text.count("easyocr") == 1  # one heading for twelve files with the same error
    assert "Failed to load (12)" in text and "... and 2 more" in text
    assert "deck0.pdf" in text and "deck11.pdf" not in text
    assert "ValueError: bad" in text
    assert "--rebuild" in text and "edited.pdf" in text
    assert "empty.ipynb" in text
    assert "1 identical copy" in text


def test_summary_with_only_duplicates_is_one_line():
    from src.ingestion.report import DuplicateFile, IngestionReport

    text = IngestionReport(duplicates=[DuplicateFile(key="b", original="a")]).format_summary()

    assert "NOT indexed" not in text
    assert "1 identical copy" in text


def test_unsupported_extension_is_reported(fake_pipeline):
    docs = fake_pipeline.paths.docs
    (docs / "notes.txt").write_text("hello", encoding="utf-8")

    report = pipeline.ingest_files([docs / "notes.txt"])

    assert _skipped(report)["notes.txt"].reason == "load_failed"
