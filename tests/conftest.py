import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ctie.config import Settings

type RawFactory = Callable[..., dict[str, Any]]


class FakeEmbedder:
    """Gives texts that share words similar vectors, without loading a real model."""

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    def _vector(self, text: str) -> NDArray[np.float32]:
        vector = np.full(512, 1e-3, dtype=np.float32)
        for word in text.lower().split():
            vector[zlib.crc32(word.strip(".,:;()?*").encode()) % 512] += 1
        return vector / np.float32(np.linalg.norm(vector))

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.embedded += texts
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._vector(text)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, request_interval_seconds=0)


@pytest.fixture(scope="session")
def make_raw() -> RawFactory:
    """Build a small record in the API's shape."""

    def build(nct_id: str = "NCT00000001", **protocol: Any) -> dict[str, Any]:
        return {
            "protocolSection": {
                "identificationModule": {"nctId": nct_id, "briefTitle": "A trial of metformin"},
                "statusModule": {
                    "overallStatus": "RECRUITING",
                    "startDateStruct": {"date": "2024-03"},
                    "studyFirstPostDateStruct": {"date": "2024-01-15"},
                    "lastUpdatePostDateStruct": {"date": "2025-06-30"},
                },
                "designModule": {
                    "studyType": "INTERVENTIONAL",
                    "phases": ["PHASE2", "PHASE3"],
                    "enrollmentInfo": {"count": 120},
                },
                "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
                "eligibilityModule": {
                    "eligibilityCriteria": "Inclusion Criteria:\n\n* HbA1c \\>= 7%",
                    "minimumAge": "18 Years",
                    "sex": "ALL",
                },
                **protocol,
            },
            "derivedSection": {
                "conditionBrowseModule": {
                    "meshes": [{"id": "D003924", "term": "Diabetes Mellitus, Type 2"}],
                    "ancestors": [{"id": "D003920", "term": "Diabetes Mellitus"}],
                }
            },
        }

    return build
