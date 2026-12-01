"""What an ingestion run did, including every file it did not index and why."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

SkipReason = Literal["load_failed", "no_chunks", "changed"]


class SkippedFile(BaseModel):
    key: str
    reason: SkipReason
    detail: str = ""  # e.g. the exception text for a failed load


class DuplicateFile(BaseModel):
    key: str
    original: str  # the file whose chunks hold this identical content


class IngestionReport(BaseModel):
    new_chunks: int = 0
    ingested: int = 0  # files that added chunks this run
    unchanged: int = 0  # already in the index, nothing to do
    skipped: list[SkippedFile] = []
    duplicates: list[DuplicateFile] = []

    def format_summary(self) -> str:
        """Text printed at the end of a run; an empty string means nothing to flag.

        Skipped files are not searchable, so they are grouped by reason (and failed
        loads by error, so one missing library reads as one problem) with the next
        step for each. Identical copies are harmless and only counted.
        """
        lines: list[str] = []
        if self.skipped:
            lines.append(f"\n{len(self.skipped)} file(s) were NOT indexed and cannot be searched:")
            failed = [s for s in self.skipped if s.reason == "load_failed"]
            for detail in dict.fromkeys(s.detail for s in failed):
                group = [s.key for s in failed if s.detail == detail]
                lines.append(f"\n  Failed to load ({len(group)}): {detail or 'unknown error'}")
                lines += _listing(group)
            changed = [s.key for s in self.skipped if s.reason == "changed"]
            if changed:
                lines.append(
                    f"\n  Changed since they were indexed ({len(changed)}): "
                    "run `python scripts/ingest.py --rebuild` to pick up the new version"
                )
                lines += _listing(changed)
            empty = [s.key for s in self.skipped if s.reason == "no_chunks"]
            if empty:
                lines.append(
                    f"\n  No text to index ({len(empty)}): empty, or shorter than "
                    "ingestion.min_chunk_size"
                )
                lines += _listing(empty)
        if self.duplicates:
            lines.append(f"\n{len(self.duplicates)} identical copy(ies) were not indexed twice.")
        return "\n".join(lines)


_MAX_LISTED = 10


def _listing(keys: list[str]) -> list[str]:
    shown = [f"    - {k}" for k in keys[:_MAX_LISTED]]
    if len(keys) > _MAX_LISTED:
        shown.append(f"    ... and {len(keys) - _MAX_LISTED} more")
    return shown
