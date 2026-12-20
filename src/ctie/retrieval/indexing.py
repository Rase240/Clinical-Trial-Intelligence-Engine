"""Build the chunk table and the vector index from the stored studies."""

from collections import Counter

import structlog

from ctie.models import Chunk, Study
from ctie.retrieval.chunking import chunk_study
from ctie.retrieval.embeddings import Embedder
from ctie.stores.sqlite import StudyStore
from ctie.stores.vectors import Metadata, VectorStore

log = structlog.get_logger(__name__)

_METADATA_BATCH = 1_000


def _metadata(chunk: Chunk, study: Study) -> Metadata:
    metadata: dict[str, str | list[str]] = {
        "nct_id": chunk.nct_id,
        "section": chunk.section.value,
        "status": study.status.value,
        "source_hash": study.source_hash(),
        "text_hash": chunk.text_hash(),
        "phases": [phase.value for phase in study.phases],
        "condition_ids": [term.id for term in study.condition_concepts],
    }
    # Chroma rejects empty lists, so leave those keys out.
    return {key: value for key, value in metadata.items() if value != []}


def build_vector_index(
    store: StudyStore, vectors: VectorStore, embedder: Embedder, batch_size: int
) -> Counter[str]:
    """Embed new and changed chunks only. Safe to stop and run again."""
    wanted: dict[str, Metadata] = {}
    lengths: dict[str, int] = {}

    def chunks() -> list[Chunk]:
        result = []
        for study in store.iter_studies():
            for chunk in chunk_study(study, embedder.count_tokens):
                wanted[chunk.chunk_id] = _metadata(chunk, study)
                lengths[chunk.chunk_id] = len(chunk.text)
                result.append(chunk)
        return result

    store.replace_chunks(chunks())
    log.info("chunks_stored", count=len(wanted))

    existing = vectors.all_metadata()
    vectors.fingerprint = None  # the index is incomplete until this function finishes

    stale = sorted(existing.keys() - wanted.keys())
    to_embed: list[str] = []
    to_relabel: list[str] = []
    for chunk_id, metadata in wanted.items():
        old = existing.get(chunk_id)
        if old is None or old["text_hash"] != metadata["text_hash"]:
            to_embed.append(chunk_id)
        elif dict(old) != metadata:
            to_relabel.append(chunk_id)

    for start in range(0, len(stale), _METADATA_BATCH):
        vectors.delete(stale[start : start + _METADATA_BATCH])
    for start in range(0, len(to_relabel), _METADATA_BATCH):
        ids = to_relabel[start : start + _METADATA_BATCH]
        vectors.update_metadata(ids, [wanted[i] for i in ids])

    # Texts in a batch are padded to the longest one, so group similar lengths together.
    to_embed.sort(key=lambda chunk_id: lengths[chunk_id], reverse=True)
    for start in range(0, len(to_embed), batch_size):
        ids = to_embed[start : start + batch_size]
        batch = store.get_chunks(ids)
        vectors.upsert(
            ids,
            embedder.embed_documents([batch[i].embedding_text() for i in ids]),
            [wanted[i] for i in ids],
        )
        if start // batch_size % 50 == 0:
            log.info("embedding", done=start + len(ids), total=len(to_embed))

    vectors.fingerprint = store.fingerprint()
    return Counter(
        chunks=len(wanted),
        embedded=len(to_embed),
        relabelled=len(to_relabel),
        removed=len(stale),
        unchanged=len(wanted) - len(to_embed) - len(to_relabel),
    )
