from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest
from conftest import RawFactory

from ctie.config import Settings
from ctie.ingest import snapshot
from ctie.ingest.client import ClinicalTrialsClient
from ctie.ingest.pipeline import TooManyRejectsError, load_snapshot
from ctie.ingest.snapshot import SnapshotManifest, download_snapshot, load_manifest
from ctie.stores.sqlite import StudyStore

A, B, C = "NCT00000001", "NCT00000002", "NCT00000003"


def save_snapshot(
    settings: Settings, name: str, *buckets: list[dict[str, Any]]
) -> SnapshotManifest:
    directory = settings.raw_dir / name
    directory.mkdir(parents=True)
    for number, studies in enumerate(buckets):
        snapshot._write_bucket(directory / f"b{number}.json.gz", studies)
    return SnapshotManifest(
        snapshot_id=name,
        data_timestamp="2026-12-18T10:00:05",
        studies_per_bucket=10,
        areas={},
        buckets={f"b{number}": len(studies) for number, studies in enumerate(buckets)},
    )


def test_second_load_changes_nothing(settings: Settings, make_raw: RawFactory) -> None:
    # B appears in two buckets, as a trial about both cancer and diabetes would.
    manifest = save_snapshot(settings, "s", [make_raw(A), make_raw(B)], [make_raw(B)])
    with StudyStore(settings.database_path) as store:
        assert load_snapshot(store, settings, manifest)["inserted"] == 2
        second = load_snapshot(store, settings, manifest)

    assert second["unchanged"] == 2
    assert second["inserted"] == second["updated"] == second["removed"] == 0


def test_new_snapshot_updates_adds_and_removes(settings: Settings, make_raw: RawFactory) -> None:
    edited = make_raw(B, descriptionModule={"briefSummary": "Edited"})
    old = save_snapshot(settings, "old", [make_raw(A), make_raw(B)])
    new = save_snapshot(settings, "new", [edited, make_raw(C)])
    with StudyStore(settings.database_path) as store:
        load_snapshot(store, settings, old)
        counts = load_snapshot(store, settings, new)
        stored = store.get(B)

        assert (counts["updated"], counts["inserted"], counts["removed"]) == (1, 1, 1)
        assert stored is not None
        assert stored.brief_summary == "Edited"
        assert store.get(A) is None


def test_rejects_are_recorded_with_a_reason(settings: Settings, make_raw: RawFactory) -> None:
    tolerant = settings.model_copy(update={"max_reject_rate": 0.5})
    manifest = save_snapshot(settings, "s", [make_raw(A), make_raw(B, conditionsModule={})])
    with StudyStore(settings.database_path) as store:
        assert load_snapshot(store, tolerant, manifest)["rejected"] == 1

    report = (settings.rejects_dir / "s.jsonl").read_text(encoding="utf-8")
    assert B in report
    assert "conditions" in report


def test_too_many_rejects_leaves_the_database_untouched(
    settings: Settings, make_raw: RawFactory
) -> None:
    good = save_snapshot(settings, "good", [make_raw(A)])
    bad = save_snapshot(settings, "bad", [make_raw(B), make_raw(C, conditionsModule={})])
    with StudyStore(settings.database_path) as store:
        load_snapshot(store, settings, good)
        with pytest.raises(TooManyRejectsError):
            load_snapshot(store, settings, bad)
        run = store.latest_run()

        assert store.get(A) is not None
        assert store.get(B) is None
        assert run is not None
        assert run["status"] == "failed"


def test_interrupted_download_resumes(
    settings: Settings, make_raw: RawFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshot, "AREAS", {"diabetes": "diabetes"})
    years: list[str] = []
    offline_after = 3

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/version"):
            return httpx.Response(200, json={"dataTimestamp": "2026-12-18T10:00:05"})
        if len(years) == offline_after:
            return httpx.Response(400)
        years.append(request.url.params["filter.advanced"].split("RANGE[")[1][:4])
        return httpx.Response(200, json={"totalCount": 1, "studies": [make_raw()]})

    client = ClinicalTrialsClient(settings, httpx.MockTransport(handler), sleep=lambda _: None)
    with pytest.raises(httpx.HTTPStatusError):
        download_snapshot(client, settings)
    with pytest.raises(FileNotFoundError):
        load_manifest(settings, next(settings.raw_dir.iterdir()).name)

    offline_after = -1
    manifest = download_snapshot(client, settings)

    assert years == [str(year) for year in range(2018, 2027)]  # nothing fetched twice
    assert len(manifest.buckets) == 9


def test_threads_sharing_one_store_get_their_own_rows(
    settings: Settings, make_raw: RawFactory
) -> None:
    # The web service answers several requests at once, each in its own thread.
    nct_ids = [f"NCT{number:08}" for number in range(1, 41)]
    manifest = save_snapshot(settings, "s", [make_raw(nct_id) for nct_id in nct_ids])
    with StudyStore(settings.database_path) as store:
        load_snapshot(store, settings, manifest)

        def gets_its_own(number: int) -> bool:
            nct_id = nct_ids[number % len(nct_ids)]
            found = store.get_many([nct_id])
            return list(found) == [nct_id] and found[nct_id].nct_id == nct_id

        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(gets_its_own, range(3000)))
