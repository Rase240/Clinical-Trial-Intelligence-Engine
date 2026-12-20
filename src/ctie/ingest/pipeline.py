"""Load a downloaded snapshot into SQLite."""

import json
from collections import Counter

import structlog

from ctie.config import Settings
from ctie.ingest.snapshot import SnapshotManifest, iter_raw_studies
from ctie.ingest.transform import parse_study
from ctie.stores.sqlite import StudyStore

log = structlog.get_logger(__name__)


class TooManyRejectsError(RuntimeError):
    """So many records failed that the API format has probably changed."""


def load_snapshot(
    store: StudyStore, settings: Settings, manifest: SnapshotManifest
) -> Counter[str]:
    """Make the database match the snapshot. On any error, it is left as it was."""
    counts: Counter[str] = Counter()
    rejects: list[dict[str, str]] = []
    loaded: set[str] = set()
    run_id = store.start_run(manifest.snapshot_id, manifest.data_timestamp)
    try:
        with store.transaction():
            for raw in iter_raw_studies(settings, manifest):
                try:
                    study = parse_study(raw)
                except (KeyError, ValueError) as error:
                    nct_id = raw["protocolSection"]["identificationModule"]["nctId"]
                    rejects.append({"nct_id": nct_id, "reason": repr(error)})
                    continue
                counts[store.save(study, run_id)] += 1
                loaded.add(study.nct_id)

            counts["rejected"] = len(rejects)
            total = len(loaded) + len(rejects)
            if total == 0 or len(rejects) / total > settings.max_reject_rate:
                raise TooManyRejectsError(f"{len(rejects)} of {total} records were rejected")
            counts["removed"] = store.remove_all_except(loaded)
    except BaseException:
        store.finish_run(run_id, "failed", Counter(rejected=len(rejects)))
        raise
    finally:
        _write_rejects(settings, manifest.snapshot_id, rejects)

    store.finish_run(run_id, "succeeded", counts)
    log.info("snapshot_loaded", run_id=run_id, snapshot_id=manifest.snapshot_id, **counts)
    return counts


def _write_rejects(settings: Settings, snapshot_id: str, rejects: list[dict[str, str]]) -> None:
    settings.rejects_dir.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(reject, ensure_ascii=False) + "\n" for reject in rejects)
    (settings.rejects_dir / f"{snapshot_id}.jsonl").write_text(lines, encoding="utf-8")
