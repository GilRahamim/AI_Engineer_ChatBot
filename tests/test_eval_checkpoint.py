from __future__ import annotations

import math

import pytest

from src.evaluation.checkpoint import EvalCheckpoint

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
GOOD = dict.fromkeys(METRICS, 0.5)


def test_answers_and_scores_survive_a_restart(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    ck = EvalCheckpoint(path, config_hash="h1")
    ck.save_answer("q001", {"id": "q001", "generated_answer": "a"}, ["ctx"])
    ck.save_scores("q001", GOOD)

    again = EvalCheckpoint(path, config_hash="h1", resume=True)

    assert again.answer("q001") == ({"id": "q001", "generated_answer": "a"}, ["ctx"])
    assert again.scores("q001") == GOOD


def test_unfinished_question_is_not_reported_as_done(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    ck = EvalCheckpoint(path, config_hash="h1")
    ck.save_answer("q001", {"id": "q001"}, [])

    again = EvalCheckpoint(path, config_hash="h1", resume=True)

    assert again.answer("q001") is not None
    assert again.scores("q001") is None
    assert again.answer("q002") is None


def test_scores_with_nan_are_judged_again(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    ck = EvalCheckpoint(path, config_hash="h1")
    ck.save_answer("q001", {"id": "q001"}, [])
    ck.save_scores("q001", {**GOOD, "faithfulness": math.nan})

    again = EvalCheckpoint(path, config_hash="h1", resume=True)

    assert again.scores("q001") is None  # a timed-out judge call is retried, not trusted
    assert again.answer("q001") is not None  # but the answer is not regenerated


def test_without_resume_the_old_file_is_discarded(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    EvalCheckpoint(path, config_hash="h1").save_answer("q001", {"id": "q001"}, [])

    fresh = EvalCheckpoint(path, config_hash="h1", resume=False)

    assert fresh.answer("q001") is None
    assert not path.exists() or path.read_text() == ""


def test_resume_refuses_a_checkpoint_from_another_config(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    EvalCheckpoint(path, config_hash="old").save_answer("q001", {"id": "q001"}, [])

    with pytest.raises(ValueError, match="different config"):
        EvalCheckpoint(path, config_hash="new", resume=True)


def test_resume_with_no_file_starts_empty(tmp_path):
    ck = EvalCheckpoint(tmp_path / "missing.jsonl", config_hash="h1", resume=True)

    assert ck.answer("q001") is None


def test_a_torn_last_line_from_a_crash_is_ignored(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    ck = EvalCheckpoint(path, config_hash="h1")
    ck.save_answer("q001", {"id": "q001"}, [])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"kind": "answer", "id": "q002", "entr')  # power cut mid-write

    again = EvalCheckpoint(path, config_hash="h1", resume=True)

    assert again.answer("q001") is not None
    assert again.answer("q002") is None
