from pathlib import Path

import numpy as np
import pytest
from conftest import FakeEmbedder, RawFactory

from ctie.ingest.transform import parse_study
from ctie.retrieval.indexing import build_vector_index
from ctie.stores.sqlite import StudyStore
from ctie.stores.vectors import VectorStore


@pytest.fixture
def stores(tmp_path: Path, make_raw: RawFactory) -> tuple[StudyStore, VectorStore]:
    store = StudyStore(tmp_path / "test.db")
    run = store.start_run("snapshot", "2026-01-01T00:00:00")
    store.save(parse_study(make_raw("NCT00000001")), run)
    asthma = make_raw("NCT00000002", conditionsModule={"conditions": ["Asthma"]})
    store.save(parse_study(asthma), run)
    return store, VectorStore(tmp_path / "vectors")


def test_index_then_search(stores: tuple[StudyStore, VectorStore], embedder: FakeEmbedder) -> None:
    store, vectors = stores
    counts = build_vector_index(store, vectors, embedder, batch_size=2)
    assert counts["embedded"] == counts["chunks"] == vectors.count() == store.count_chunks() == 4
    assert vectors.fingerprint == store.fingerprint()

    best, similarity = vectors.search([embedder.embed_query("conditions: asthma")], limit=1)[0][0]
    assert best == "NCT00000002:description:0"
    assert 0 < similarity <= 1.0001
    [only_first] = vectors.search(
        [embedder.embed_query("asthma")], limit=10, nct_ids=["NCT00000001"]
    )
    assert {chunk_id.split(":")[0] for chunk_id, _ in only_first} == {"NCT00000001"}

    both = [embedder.embed_query("asthma"), embedder.embed_query("diabetes")]
    together = [[chunk_id for chunk_id, _ in found] for found in vectors.search(both, limit=3)]
    one_by_one = [[chunk_id for chunk_id, _ in vectors.search([v], limit=3)[0]] for v in both]
    assert together == one_by_one


def test_search_within_some_trials_is_exact(
    stores: tuple[StudyStore, VectorStore], embedder: FakeEmbedder
) -> None:
    store, vectors = stores
    build_vector_index(store, vectors, embedder, batch_size=8)
    query = embedder.embed_query("asthma eligibility")
    everything = vectors.search([query], limit=10)[0]
    [within] = vectors.search([query], limit=10, nct_ids=["NCT00000001", "NCT00000002"])
    assert dict(within) == pytest.approx(dict(everything), abs=1e-5)
    similarities = [similarity for _, similarity in within]
    assert similarities == sorted(similarities, reverse=True)

    assert len(vectors.search([query], limit=1, nct_ids=["NCT00000002"])[0]) == 1
    assert vectors.search([query, query], limit=5, nct_ids=["NCT99999999"]) == [[], []]


def test_the_saved_table_is_reused_until_the_vectors_change(
    stores: tuple[StudyStore, VectorStore], embedder: FakeEmbedder, tmp_path: Path
) -> None:
    store, vectors = stores
    build_vector_index(store, vectors, embedder, batch_size=8)
    path = tmp_path / "vectors" / "table.npz"
    first = vectors.load()
    assert path.exists()
    saved = VectorStore(tmp_path / "vectors")._saved_table()
    assert saved is not None
    assert np.array_equal(saved.ids, first.ids)
    assert np.array_equal(saved.vectors, first.vectors)

    # A table made from other data is ignored.
    vectors.fingerprint = "different"
    assert vectors._saved_table() is None
    # Changing the vectors removes both copies, so a deleted chunk cannot be found again.
    vectors.delete(["NCT00000002:description:0"])
    assert not path.exists()
    assert "NCT00000002:description:0" not in vectors.load().ids


def test_reindexing_only_touches_what_changed(
    stores: tuple[StudyStore, VectorStore], embedder: FakeEmbedder, make_raw: RawFactory
) -> None:
    store, vectors = stores
    build_vector_index(store, vectors, embedder, batch_size=8)
    assert build_vector_index(store, vectors, embedder, batch_size=8)["unchanged"] == 4

    run = store.start_run("snapshot-2", "2026-02-01T00:00:00")
    raw = make_raw("NCT00000001")
    raw["protocolSection"]["statusModule"]["overallStatus"] = "COMPLETED"
    raw["protocolSection"]["eligibilityModule"]["eligibilityCriteria"] = "Exclusion Criteria: none"
    store.save(parse_study(raw), run)
    store.remove_all_except({"NCT00000001"})
    assert vectors.fingerprint != store.fingerprint()

    embedder.embedded.clear()
    counts = build_vector_index(store, vectors, embedder, batch_size=8)
    assert counts == {"chunks": 2, "embedded": 1, "relabelled": 1, "removed": 3, "unchanged": 0}
    assert len(embedder.embedded) == 1
    metadata = vectors.all_metadata()
    assert set(metadata) == {"NCT00000001:description:0", "NCT00000001:eligibility_exclusion:0"}
    assert metadata["NCT00000001:description:0"]["status"] == "COMPLETED"


def test_an_interrupted_build_is_marked_incomplete_and_resumes(
    stores: tuple[StudyStore, VectorStore],
    embedder: FakeEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, vectors = stores
    build_vector_index(store, vectors, embedder, batch_size=8)
    assert vectors.fingerprint is not None
    vectors.delete(list(vectors.all_metadata()))
    real = embedder.embed_documents
    calls = iter([real])

    def fails_second_time(texts: list[str]) -> object:
        for embed in calls:
            return embed(texts)
        raise KeyboardInterrupt

    monkeypatch.setattr(embedder, "embed_documents", fails_second_time)
    with pytest.raises(KeyboardInterrupt):
        build_vector_index(store, vectors, embedder, batch_size=1)
    assert vectors.fingerprint is None

    monkeypatch.setattr(embedder, "embed_documents", real)
    assert build_vector_index(store, vectors, embedder, batch_size=1)["embedded"] == 3
