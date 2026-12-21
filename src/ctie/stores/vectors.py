"""ChromaDB store: one vector per chunk. The chunk text itself stays in SQLite."""

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from numpy.typing import NDArray

_COLLECTION = "trial_chunks"
_PAGE = 10_000

type Metadata = Mapping[str, Any]


class _Table:
    """Every vector in memory, to compare a query with all of them exactly.

    Chroma finds neighbours in milliseconds by following links between similar vectors. With a
    filter that covers thousands of trials it has to check each one, and that took most of a
    second. Multiplying a query by the whole table takes about 20 ms and misses nothing.
    """

    def __init__(self, ids: NDArray[np.str_], vectors: NDArray[np.float32]) -> None:
        self.ids = ids
        self.vectors = vectors
        self._trials = np.array([_number(chunk_id) for chunk_id in ids], dtype=np.int64)

    def search(
        self, queries: NDArray[np.float32], limit: int, nct_ids: Sequence[str]
    ) -> list[list[tuple[str, float]]]:
        allowed = np.flatnonzero(np.isin(self._trials, [_number(nct_id) for nct_id in nct_ids]))
        # All vectors have length 1, so multiplying them gives the cosine similarity.
        similarities = (queries @ self.vectors.T)[:, allowed]
        limit = min(limit, len(allowed))
        results = []
        for row in similarities:
            # Pick out the best few first, because sorting every row of the table is slow.
            best = np.argpartition(-row, limit - 1)[:limit] if limit else np.arange(0)
            best = best[np.argsort(-row[best], kind="stable")]
            results.append([(str(self.ids[allowed[i]]), float(row[i])) for i in best])
        return results


def _number(record_id: str) -> int:
    """The digits of a trial number, from "NCT01234567" or a chunk ID that starts with it."""
    return int(record_id[3:11])


class VectorStore:
    def __init__(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._table: _Table | None = None
        self._table_path = path / "table.npz"
        self._loading = threading.Lock()
        client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # We always pass our own vectors, so Chroma must not load a model of its own.
        self._collection = client.get_or_create_collection(
            _COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def count(self) -> int:
        return self._collection.count()

    def all_metadata(self) -> dict[str, Metadata]:
        entries: dict[str, Metadata] = {}
        for offset in range(0, self.count(), _PAGE):
            page = self._collection.get(limit=_PAGE, offset=offset, include=["metadatas"])
            entries |= dict(zip(page["ids"], page["metadatas"] or [], strict=True))
        return entries

    def upsert(
        self, ids: list[str], vectors: NDArray[np.float32], metadatas: list[Metadata]
    ) -> None:
        self._forget_table()
        self._collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas)

    def update_metadata(self, ids: list[str], metadatas: list[Metadata]) -> None:
        self._collection.update(ids=ids, metadatas=metadatas)

    def delete(self, ids: list[str]) -> None:
        self._forget_table()
        self._collection.delete(ids=ids)

    def search(
        self,
        vectors: Sequence[NDArray[np.float32]],
        limit: int,
        nct_ids: Sequence[str] | None = None,
    ) -> list[list[tuple[str, float]]]:
        """The nearest chunks to each vector as (chunk ID, similarity), optionally only within
        some trials.
        """
        if nct_ids is not None:
            return self.load().search(np.stack(vectors), limit, nct_ids)
        result = self._collection.query(
            query_embeddings=[vector.tolist() for vector in vectors],
            n_results=limit,
            include=["distances"],
        )
        # Cosine distance runs from 0 (same direction) upwards. Similarity reads more naturally.
        return [
            [(i, 1.0 - d) for i, d in zip(ids, distances, strict=True)]
            for ids, distances in zip(result["ids"], result["distances"] or [], strict=True)
        ]

    def load(self) -> _Table:
        """Copy the vectors into memory. A saved copy makes this quick after the first time."""
        with self._loading:
            if self._table is None:
                self._table = self._saved_table() or self._read_table()
            return self._table

    def _saved_table(self) -> _Table | None:
        if self.fingerprint is None or not self._table_path.exists():
            return None
        with np.load(self._table_path) as saved:
            if str(saved["fingerprint"]) != self.fingerprint or len(saved["ids"]) != self.count():
                return None
            return _Table(saved["ids"], saved["vectors"])

    def _read_table(self) -> _Table:
        ids: list[str] = []
        pages = []
        for offset in range(0, self.count(), _PAGE):
            page = self._collection.get(limit=_PAGE, offset=offset, include=["embeddings"])
            ids += page["ids"]
            pages.append(np.asarray(page["embeddings"], dtype=np.float32))
        table = _Table(np.array(ids), np.vstack(pages))
        if self.fingerprint is not None:
            # Write to another name first, so that a stopped program cannot leave half a file.
            partial = self._table_path.with_suffix(".partial.npz")
            np.savez(
                partial,
                ids=table.ids,
                vectors=table.vectors,
                fingerprint=np.array(self.fingerprint),
            )
            partial.replace(self._table_path)
        return table

    def _forget_table(self) -> None:
        self._table = None
        self._table_path.unlink(missing_ok=True)

    @property
    def fingerprint(self) -> str | None:
        """Which version of the trial data this index was built from. None if incomplete."""
        value = (self._collection.metadata or {}).get("fingerprint")
        return value if isinstance(value, str) and value else None

    @fingerprint.setter
    def fingerprint(self, value: str | None) -> None:
        self._collection.modify(metadata={"fingerprint": value or ""})
