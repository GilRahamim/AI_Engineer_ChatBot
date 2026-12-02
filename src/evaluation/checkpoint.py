"""Crash-safe progress file for a full RAGAS run.

A run answers every question, then judges each answer, which takes close to an hour.
Each finished step is appended to a JSONL file as soon as it exists, so a crash costs at
most the step in progress. ``resume=True`` reloads it; otherwise any old file is discarded.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class EvalCheckpoint:
    def __init__(self, path: Path, config_hash: str, resume: bool = False) -> None:
        self.path = path
        self.config_hash = config_hash
        self._answers: dict[str, tuple[dict, list[str]]] = {}
        self._scores: dict[str, dict[str, float]] = {}
        if resume:
            self._load()
        elif path.exists():
            path.unlink()

    def answer(self, qid: str) -> tuple[dict, list[str]] | None:
        """The saved per-question entry and its contexts, or None if not generated yet."""
        return self._answers.get(qid)

    def scores(self, qid: str) -> dict[str, float] | None:
        """Saved judge scores, or None when missing or incomplete (NaN = a judge timeout)."""
        saved = self._scores.get(qid)
        if saved is None or any(_is_nan(v) for v in saved.values()):
            return None
        return saved

    def save_answer(self, qid: str, entry: dict, contexts: list[str]) -> None:
        self._answers[qid] = (entry, contexts)
        self._append({"kind": "answer", "id": qid, "entry": entry, "contexts": contexts})

    def save_scores(self, qid: str, scores: dict[str, float]) -> None:
        self._scores[qid] = scores
        self._append({"kind": "scores", "id": qid, "scores": scores})

    def _append(self, record: dict[str, Any]) -> None:
        record["config_hash"] = self.config_hash
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Ignoring a partly written checkpoint line (crash mid-write)")
                continue
            if record["config_hash"] != self.config_hash:
                raise ValueError(
                    f"{self.path} was written with a different config "
                    f"({record['config_hash']} vs {self.config_hash}); delete it or run without --resume"
                )
            if record["kind"] == "answer":
                self._answers[record["id"]] = (record["entry"], record["contexts"])
            else:
                self._scores[record["id"]] = record["scores"]
        logger.info("Resumed: %d answers, %d judged", len(self._answers), len(self._scores))


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)
