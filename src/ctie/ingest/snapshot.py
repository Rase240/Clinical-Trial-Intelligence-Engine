"""Download a balanced set of trials to disk, exactly as the API returns them.

The raw files are kept so cleaning rules can change without downloading again.
"""

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel

from ctie.config import Settings
from ctie.ingest.client import ClinicalTrialsClient

log = structlog.get_logger(__name__)

FIRST_YEAR = 2018
AREAS = {
    "cancer": "cancer",
    "cardiovascular": "cardiovascular disease",
    "diabetes": "diabetes",
    "neurology": "alzheimer disease OR parkinson disease OR multiple sclerosis",
    "respiratory-autoimmune": ("asthma OR COPD OR rheumatoid arthritis OR lupus OR crohn disease"),
}


class SnapshotManifest(BaseModel):
    """Written last, so its presence proves that the download finished."""

    snapshot_id: str
    data_timestamp: str
    studies_per_bucket: int
    areas: dict[str, str]
    buckets: dict[str, int]


def _bucket_query(condition: str, year: int) -> dict[str, str]:
    return {
        "query.cond": condition,
        "filter.advanced": (
            "AREA[StudyType]INTERVENTIONAL AND "
            f"AREA[StudyFirstPostDate]RANGE[{year}-01-01,{year}-12-31]"
        ),
        "fields": "protocolSection,derivedSection",
    }


def _snapshot_id(data_timestamp: str, studies_per_bucket: int) -> str:
    """Same registry data and same selection rules give the same ID."""
    rules = json.dumps([FIRST_YEAR, AREAS, studies_per_bucket], sort_keys=True)
    return f"{data_timestamp[:10]}-{hashlib.sha256(rules.encode()).hexdigest()[:8]}"


def _write_bucket(path: Path, studies: list[dict[str, Any]]) -> None:
    """Write to a temporary file first, so a crash never leaves half a bucket behind."""
    partial = path.with_suffix(".partial")
    with gzip.open(partial, "wt", encoding="utf-8") as file:
        json.dump(studies, file, ensure_ascii=False)
    partial.replace(path)


def read_bucket(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        studies: list[dict[str, Any]] = json.load(file)
    return studies


def download_snapshot(client: ClinicalTrialsClient, settings: Settings) -> SnapshotManifest:
    """Download every area and year, skipping any bucket that is already on disk."""
    data_timestamp = client.data_timestamp()
    snapshot_id = _snapshot_id(data_timestamp, settings.studies_per_bucket)
    directory = settings.raw_dir / snapshot_id
    if (directory / "manifest.json").exists():
        log.info("snapshot_already_complete", snapshot_id=snapshot_id)
        return load_manifest(settings, snapshot_id)

    directory.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, int] = {}
    for area, condition in AREAS.items():
        for year in range(FIRST_YEAR, int(data_timestamp[:4]) + 1):
            name = f"{area}-{year}"
            path = directory / f"{name}.json.gz"
            if path.exists():
                buckets[name] = len(read_bucket(path))
                log.info("bucket_already_downloaded", bucket=name, studies=buckets[name])
                continue
            studies = client.fetch_studies(
                _bucket_query(condition, year), settings.studies_per_bucket
            )
            _write_bucket(path, studies)
            buckets[name] = len(studies)
            log.info("bucket_downloaded", bucket=name, studies=len(studies))

    if client.data_timestamp() != data_timestamp:
        log.warning("registry_updated_during_download", snapshot_id=snapshot_id)

    manifest = SnapshotManifest(
        snapshot_id=snapshot_id,
        data_timestamp=data_timestamp,
        studies_per_bucket=settings.studies_per_bucket,
        areas=AREAS,
        buckets=buckets,
    )
    (directory / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_manifest(settings: Settings, snapshot_id: str) -> SnapshotManifest:
    path = settings.raw_dir / snapshot_id / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"no complete snapshot at {path.parent}")
    return SnapshotManifest.model_validate_json(path.read_text(encoding="utf-8"))


def iter_raw_studies(settings: Settings, manifest: SnapshotManifest) -> Iterator[dict[str, Any]]:
    """Yield each study once, holding only one bucket in memory at a time."""
    seen: set[str] = set()
    for name in manifest.buckets:
        for raw in read_bucket(settings.raw_dir / manifest.snapshot_id / f"{name}.json.gz"):
            nct_id = raw["protocolSection"]["identificationModule"]["nctId"]
            if nct_id not in seen:
                seen.add(nct_id)
                yield raw
