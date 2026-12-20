"""SQLite store: the source of truth that the other stores are built from."""

import hashlib
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

from ctie.models import Chunk, Study

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id         INTEGER PRIMARY KEY,
    snapshot_id    TEXT NOT NULL,
    data_timestamp TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    status         TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    inserted       INTEGER NOT NULL DEFAULT 0,
    updated        INTEGER NOT NULL DEFAULT 0,
    unchanged      INTEGER NOT NULL DEFAULT 0,
    removed        INTEGER NOT NULL DEFAULT 0,
    rejected       INTEGER NOT NULL DEFAULT 0
) STRICT;

CREATE TABLE IF NOT EXISTS studies (
    nct_id           TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    overall_status   TEXT NOT NULL,
    record_json      TEXT NOT NULL,
    source_hash      TEXT NOT NULL,
    last_update_date TEXT NOT NULL,
    run_id           INTEGER NOT NULL REFERENCES ingest_runs (run_id)
) STRICT;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    nct_id    TEXT NOT NULL REFERENCES studies (nct_id) ON DELETE CASCADE,
    section   TEXT NOT NULL,
    ordinal   INTEGER NOT NULL,
    text      TEXT NOT NULL,
    text_hash TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS chunks_by_study ON chunks (nct_id);
"""

# SQLite limits how many "?" one statement may have, so long ID lists go in groups.
_IDS_PER_QUERY = 10_000

type Change = Literal["inserted", "updated", "unchanged"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class StudyStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # autocommit=True means transactions start only where we write BEGIN.
        # The API reads from several threads. They may share a connection only if they take turns,
        # because Python reuses prepared statements: without the lock, two threads running the same
        # SQL can receive each other's rows. Every read the API makes goes through _fetch.
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, autocommit=True, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._db.close()

    def _fetch(self, sql: str, values: Sequence[str]) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Keep every change made inside the block, or none of them."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def start_run(self, snapshot_id: str, data_timestamp: str) -> int:
        row = self._db.execute(
            "INSERT INTO ingest_runs (snapshot_id, data_timestamp, started_at, status)"
            " VALUES (?, ?, ?, 'running') RETURNING run_id",
            (snapshot_id, data_timestamp, _now()),
        ).fetchone()
        return int(row["run_id"])

    def finish_run(
        self, run_id: int, status: Literal["succeeded", "failed"], counts: Counter[str]
    ) -> None:
        self._db.execute(
            "UPDATE ingest_runs SET finished_at = ?, status = ?, inserted = ?, updated = ?,"
            " unchanged = ?, removed = ?, rejected = ? WHERE run_id = ?",
            (
                _now(),
                status,
                counts["inserted"],
                counts["updated"],
                counts["unchanged"],
                counts["removed"],
                counts["rejected"],
                run_id,
            ),
        )

    def save(self, study: Study, run_id: int) -> Change:
        """Insert or update a study, leaving it alone if nothing changed."""
        source_hash = study.source_hash()
        existing = self._db.execute(
            "SELECT source_hash FROM studies WHERE nct_id = ?", (study.nct_id,)
        ).fetchone()
        if existing is not None and existing["source_hash"] == source_hash:
            return "unchanged"
        self._db.execute(
            "INSERT INTO studies VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (nct_id) DO UPDATE SET title = excluded.title,"
            " overall_status = excluded.overall_status, record_json = excluded.record_json,"
            " source_hash = excluded.source_hash, last_update_date = excluded.last_update_date,"
            " run_id = excluded.run_id",
            (
                study.nct_id,
                study.title,
                study.status,
                study.model_dump_json(),
                source_hash,
                study.last_update_date.isoformat(),
                run_id,
            ),
        )
        return "inserted" if existing is None else "updated"

    def remove_all_except(self, nct_ids: set[str]) -> int:
        """Drop studies that are no longer in the snapshot."""
        stored = {row["nct_id"] for row in self._db.execute("SELECT nct_id FROM studies")}
        stale = stored - nct_ids
        self._db.executemany("DELETE FROM studies WHERE nct_id = ?", [(i,) for i in stale])
        return len(stale)

    def get(self, nct_id: str) -> Study | None:
        return self.get_many([nct_id]).get(nct_id)

    def iter_studies(self) -> Iterator[Study]:
        for row in self._db.execute("SELECT record_json FROM studies ORDER BY nct_id"):
            yield Study.model_validate_json(row["record_json"])

    def count(self) -> int:
        return int(self._db.execute("SELECT count(*) FROM studies").fetchone()[0])

    def latest_run(self) -> dict[str, str | int | None] | None:
        row = self._db.execute("SELECT * FROM ingest_runs ORDER BY run_id DESC LIMIT 1").fetchone()
        return None if row is None else dict(row)

    def get_many(self, nct_ids: Sequence[str]) -> dict[str, Study]:
        studies: dict[str, Study] = {}
        for start in range(0, len(nct_ids), _IDS_PER_QUERY):
            group = nct_ids[start : start + _IDS_PER_QUERY]
            marks = ",".join("?" * len(group))
            rows = self._fetch(
                f"SELECT nct_id, record_json FROM studies WHERE nct_id IN ({marks})", group
            )
            studies |= {
                row["nct_id"]: Study.model_validate_json(row["record_json"]) for row in rows
            }
        return studies

    def fingerprint(self) -> str:
        """One hash for the whole collection, used to spot a search index that is out of date."""
        digest = hashlib.sha256()
        for row in self._db.execute("SELECT nct_id, source_hash FROM studies ORDER BY nct_id"):
            digest.update(f"{row['nct_id']}:{row['source_hash']}\n".encode())
        return digest.hexdigest()

    def replace_chunks(self, chunks: Iterable[Chunk]) -> int:
        """Make the chunk table hold exactly these chunks. Returns how many there are."""
        with self.transaction():
            self._db.execute("CREATE TEMP TABLE IF NOT EXISTS seen (chunk_id TEXT PRIMARY KEY)")
            self._db.execute("DELETE FROM seen")
            for chunk in chunks:
                self._db.execute("INSERT INTO seen VALUES (?)", (chunk.chunk_id,))
                self._db.execute(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (chunk_id)"
                    " DO UPDATE SET text = excluded.text, text_hash = excluded.text_hash"
                    " WHERE text_hash != excluded.text_hash",
                    (
                        chunk.chunk_id,
                        chunk.nct_id,
                        chunk.section,
                        chunk.ordinal,
                        chunk.text,
                        chunk.text_hash(),
                    ),
                )
            self._db.execute("DELETE FROM chunks WHERE chunk_id NOT IN (SELECT chunk_id FROM seen)")
        return self.count_chunks()

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        chunks: dict[str, Chunk] = {}
        for start in range(0, len(chunk_ids), _IDS_PER_QUERY):
            group = chunk_ids[start : start + _IDS_PER_QUERY]
            marks = ",".join("?" * len(group))
            rows = self._fetch(
                "SELECT chunk_id, nct_id, section, ordinal, title, text FROM chunks"
                f" JOIN studies USING (nct_id) WHERE chunk_id IN ({marks})",
                group,
            )
            chunks |= {row["chunk_id"]: Chunk.model_validate(dict(row)) for row in rows}
        return chunks

    def count_chunks(self) -> int:
        return int(self._db.execute("SELECT count(*) FROM chunks").fetchone()[0])
