"""ChromaDB store: one vector per chunk. The chunk text itself stays in SQLite."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import chromadb
import numpy as np
from chromadb.api.types import Where
from chromadb.config import Settings as ChromaSettings
from numpy.typing import NDArray

_COLLECTION = "trial_chunks"
_PAGE = 10_000

type Metadata = Mapping[str, Any]


class VectorStore:
    def __init__(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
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
        self._collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas)

    def update_metadata(self, ids: list[str], metadatas: list[Metadata]) -> None:
        self._collection.update(ids=ids, metadatas=metadatas)

    def delete(self, ids: list[str]) -> None:
        self._collection.delete(ids=ids)

    def search(
        self,
        vectors: Sequence[NDArray[np.float32]],
        limit: int,
        nct_ids: Sequence[str] | None = None,
    ) -> list[list[tuple[str, float]]]:
        """The nearest chunks to each vector as (chunk ID, similarity), optionally only within
        some trials. Applying that limit is the slow part, and it is done once for all vectors.
        """
        # cast: Chroma's type hints do not accept a plain list of strings here.
        where = None if nct_ids is None else cast(Where, {"nct_id": {"$in": list(nct_ids)}})
        result = self._collection.query(
            query_embeddings=[vector.tolist() for vector in vectors],
            n_results=limit,
            where=where,
            include=["distances"],
        )
        # Cosine distance runs from 0 (same direction) upwards. Similarity reads more naturally.
        return [
            [(i, 1.0 - d) for i, d in zip(ids, distances, strict=True)]
            for ids, distances in zip(result["ids"], result["distances"] or [], strict=True)
        ]

    @property
    def fingerprint(self) -> str | None:
        """Which version of the trial data this index was built from. None if incomplete."""
        value = (self._collection.metadata or {}).get("fingerprint")
        return value if isinstance(value, str) and value else None

    @fingerprint.setter
    def fingerprint(self, value: str | None) -> None:
        self._collection.modify(metadata={"fingerprint": value or ""})
