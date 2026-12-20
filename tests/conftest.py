import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from ctie.agent.schemas import Usage
from ctie.config import Settings
from ctie.ingest.transform import parse_study
from ctie.models import Study
from ctie.retrieval.indexing import build_vector_index
from ctie.retrieval.search import TrialSearch
from ctie.stores.graph import GraphStore
from ctie.stores.sqlite import StudyStore
from ctie.stores.vectors import VectorStore

ONTOLOGY = Path(__file__).parents[1] / "ontology" / "ctie.ttl"

type RawFactory = Callable[..., dict[str, Any]]


USAGE = Usage(llm_calls=1, input_tokens=100, output_tokens=10)


class ScriptedModel:
    """Returns prepared replies in order, and remembers what it was asked."""

    def __init__(self, *replies: dict[str, Any] | Exception) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def generate[T: BaseModel](
        self, schema: type[T], system: str, user: str
    ) -> tuple[T, Usage]:
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return schema.model_validate(reply), USAGE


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


def _raw(make_raw: RawFactory, number: int, **changes: Any) -> dict[str, Any]:
    """A diabetes trial in adults, with the given parts replaced."""
    raw = make_raw(f"NCT{number:08}")
    protocol = raw["protocolSection"]
    protocol["identificationModule"]["briefTitle"] = changes.get("title", "A trial")
    protocol["statusModule"]["overallStatus"] = changes.get("status", "RECRUITING")
    protocol["designModule"]["phases"] = changes.get("phases", ["PHASE3"])
    protocol["designModule"]["enrollmentInfo"]["count"] = changes.get("enrollment", 100)
    protocol["statusModule"]["startDateStruct"]["date"] = changes.get("start", "2024-03")
    protocol["conditionsModule"]["conditions"] = changes.get("conditions", ["Type 2 Diabetes"])
    protocol["eligibilityModule"] |= changes.get("eligibility", {})
    drugs = changes.get("drugs", [("Metformin", [])])
    protocol["armsInterventionsModule"] = {
        "interventions": [{"type": "DRUG", "name": n, "otherNames": o} for n, o in drugs]
    }
    protocol["contactsLocationsModule"] = {
        "locations": [{"country": c} for c in changes.get("countries", ["France"])]
    }
    protocol["sponsorCollaboratorsModule"] = {"leadSponsor": {"name": "Acme Pharma, Inc."}}
    if "mesh" in changes:
        raw["derivedSection"]["conditionBrowseModule"] = changes["mesh"]
    return raw


ASTHMA = {"meshes": [{"id": "D001249", "term": "Asthma"}], "ancestors": []}


@pytest.fixture(scope="session")
def trials(make_raw: RawFactory) -> list[Study]:
    return [
        parse_study(raw)
        for raw in (
            _raw(make_raw, 1, drugs=[("Metformin", []), ("Placebo", ["Metformin placebo"])]),
            _raw(
                make_raw,
                2,
                status="COMPLETED",
                phases=["PHASE2", "PHASE3"],
                enrollment=5,
                drugs=[("Insulin", []), ("Placebo", [])],
            ),
            _raw(
                make_raw,
                3,
                conditions=["Asthma", "No Type 2 Diabetes"],
                mesh=ASTHMA,
                drugs=[("Salbutamol", ["Ventolin"])],
                countries=["United States", "France"],
                eligibility={"minimumAge": "6 Years", "maximumAge": "17 Years", "sex": "FEMALE"},
                start="2019-01",
            ),
            # No MeSH terms at all: only the sponsor's own words can match this one.
            _raw(make_raw, 4, conditions=["Childhood Type2 Diabetes"], mesh={}),
            _raw(
                make_raw,
                5,
                conditions=["Type 2 Diabetes", "Asthma"],
                mesh={
                    "meshes": [
                        ASTHMA["meshes"][0],
                        {"id": "D003924", "term": "Diabetes Mellitus, Type 2"},
                    ],
                    "ancestors": [{"id": "D003920", "term": "Diabetes Mellitus"}],
                },
            ),
        )
    ]


@pytest.fixture(scope="session")
def search(tmp_path_factory: pytest.TempPathFactory, trials: list[Study]) -> TrialSearch:
    tmp_path = tmp_path_factory.mktemp("search")
    embedder = FakeEmbedder()
    store = StudyStore(tmp_path / "test.db")
    run = store.start_run("snapshot", "2026-01-01T00:00:00")
    for trial in trials:
        store.save(trial, run)
    vectors = VectorStore(tmp_path / "vectors")
    build_vector_index(store, vectors, embedder, batch_size=16)
    graph = GraphStore.open(tmp_path / "graph")
    graph.rebuild(ONTOLOGY, store.iter_studies(), store.fingerprint())
    assert graph.fingerprint == vectors.fingerprint == store.fingerprint()
    return TrialSearch(store, graph, vectors, embedder)
