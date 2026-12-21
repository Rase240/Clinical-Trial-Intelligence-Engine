"""The three kinds of search: exact filters, meaning, and both together."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import groupby

from pydantic import BaseModel

from ctie.config import Settings
from ctie.models import Chunk, Study
from ctie.retrieval.concepts import ConceptIndex
from ctie.retrieval.embeddings import Embedder, LocalEmbedder
from ctie.retrieval.filters import MatchedTerms, TrialFilters, build_query
from ctie.stores.graph import GraphStore
from ctie.stores.sqlite import StudyStore
from ctie.stores.vectors import VectorStore

# Reciprocal rank fusion: a passage scores 1 / (60 + position) in each list it appears in.
# 60 is the usual value. It stops first place in one list from beating a good place in both.
_FUSION = 60
_CANDIDATES = 30


class IndexNotReadyError(RuntimeError):
    """A search index is missing, half built, or older than the stored trials."""


class FilterResult(BaseModel):
    """Every trial that passes the filters, newest first."""

    nct_ids: list[str]
    terms: MatchedTerms


class Passage(BaseModel):
    chunk: Chunk
    similarity: float


class TrialSearch:
    def __init__(
        self, store: StudyStore, graph: GraphStore, vectors: VectorStore, embedder: Embedder
    ) -> None:
        self._store = store
        self._graph = graph
        self._vectors = vectors
        self._embedder = embedder
        self._concepts = ConceptIndex(graph)
        run = store.latest_run()
        self.snapshot_date = str(run["data_timestamp"])[:10] if run else "unknown"

    def filter_trials(self, filters: TrialFilters) -> FilterResult:
        terms = self._concepts.match(filters)
        rows = self._graph.select(build_query(filters, terms))
        return FilterResult(nct_ids=[row[0] for row in rows], terms=terms)

    def find_passages(
        self, query: str, limit: int, nct_ids: list[str] | None = None, per_trial: int = 2
    ) -> list[Passage]:
        """Passages closest in meaning to the query, best first.

        `per_trial` stops one long trial from filling every place. It is ignored when the search
        is limited to so few trials that the places could not be filled otherwise.
        """
        return self._find([query], limit, nct_ids, per_trial)[0]

    def _find(
        self, queries: list[str], limit: int, nct_ids: list[str] | None, per_trial: int = 2
    ) -> list[list[Passage]]:
        """One list of passages for each query. All of them search the same trials."""
        if nct_ids is not None and not nct_ids:
            return [[] for _ in queries]
        if nct_ids is not None and len(nct_ids) * per_trial < limit:
            per_trial = limit
        vectors = [self._embedder.embed_query(query) for query in queries]
        results = self._vectors.search(vectors, limit * 5, nct_ids)
        chunks = self._store.get_chunks(list({i for found in results for i, _ in found}))
        return [
            _spread(
                [Passage(chunk=chunks[i], similarity=similarity) for i, similarity in found],
                limit,
                per_trial,
            )
            for found in results
        ]

    def find_passages_in(
        self, searches: Sequence[tuple[str, list[str] | None]], limit: int, per_trial: int = 2
    ) -> list[Passage]:
        """Run several (query, trials) searches and merge them, best first."""
        if len(searches) == 1:
            query, nct_ids = searches[0]
            return self.find_passages(query, limit, nct_ids, per_trial)
        scopes = [nct_ids for _, nct_ids in searches if nct_ids is not None]
        if len(scopes) == len(searches) and len(set().union(*scopes)) * per_trial < limit:
            per_trial = limit  # the same exception as in find_passages
        scores: defaultdict[str, float] = defaultdict(float)
        found: dict[str, Passage] = {}
        # Neighbouring searches of the same trials go to the database together.
        for nct_ids, group in groupby(searches, key=lambda search: search[1]):
            for passages in self._find([query for query, _ in group], _CANDIDATES, nct_ids):
                for rank, passage in enumerate(passages, 1):
                    scores[passage.chunk.chunk_id] += 1 / (_FUSION + rank)
                    found[passage.chunk.chunk_id] = passage

        merged = sorted(scores, key=lambda chunk_id: -scores[chunk_id])
        return _spread([found[chunk_id] for chunk_id in merged], limit, per_trial)

    def get_trials(self, nct_ids: list[str]) -> dict[str, Study]:
        return self._store.get_many(nct_ids)


def _spread(passages: list[Passage], limit: int, per_trial: int) -> list[Passage]:
    """The first `limit` passages, with at most `per_trial` from any one trial."""
    kept: list[Passage] = []
    used: Counter[str] = Counter()
    for passage in passages:
        if used[passage.chunk.nct_id] < per_trial:
            used[passage.chunk.nct_id] += 1
            kept.append(passage)
        if len(kept) == limit:
            break
    return kept


def open_search(settings: Settings) -> TrialSearch:
    """Open every store, refusing to mix data from different versions."""
    missing = [
        path
        for path in (settings.database_path, settings.graph_dir, settings.vectors_dir)
        if not path.exists()
    ]
    if missing:
        raise IndexNotReadyError(f"missing {missing[0]}: run `ctie ingest`, then `ctie index`")
    store = StudyStore(settings.database_path)
    graph = GraphStore.open_read_only(settings.graph_dir)
    vectors = VectorStore(settings.vectors_dir)
    current = store.fingerprint()
    for name, fingerprint in (("graph", graph.fingerprint), ("vectors", vectors.fingerprint)):
        if fingerprint != current:
            raise IndexNotReadyError(f"the {name} index is out of date: run `ctie index`")
    vectors.load()  # now, so that the first question does not have to wait for it
    embedder = LocalEmbedder(
        settings.embedding_model, settings.models_dir, settings.embedding_providers
    )
    return TrialSearch(store, graph, vectors, embedder)
