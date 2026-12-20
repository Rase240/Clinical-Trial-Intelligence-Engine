"""Oxigraph store: facts about trials as triples, queried with SPARQL."""

import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Self

from pyoxigraph import Literal, NamedNode, Quad, QuerySolutions, RdfFormat, Store

from ctie.models import MeshTerm, Study

ONTOLOGY_IRI = "https://github.com/Rase240/Clinical-Trial-Intelligence-Engine/ontology"
CT = f"{ONTOLOGY_IRI}#"
MESH = "http://id.nlm.nih.gov/mesh/"
STUDY = "https://clinicaltrials.gov/study/"
_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_SKOS = "http://www.w3.org/2004/02/skos/core#"

PREFIXES = f"""PREFIX ct:   <{CT}>
PREFIX mesh: <{MESH}>
PREFIX rdfs: <{_RDFS}>
PREFIX skos: <{_SKOS}>
"""

_TYPE = NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
_LABEL = NamedNode(f"{_RDFS}label")
_ALT_LABEL = NamedNode(f"{_SKOS}altLabel")
_CONCEPT = NamedNode(f"{_SKOS}Concept")
_DECIMAL = NamedNode("http://www.w3.org/2001/XMLSchema#decimal")
_DATE = NamedNode("http://www.w3.org/2001/XMLSchema#date")

type Triple = tuple[NamedNode, NamedNode, NamedNode | Literal]


def ct(name: str) -> NamedNode:
    return NamedNode(CT + name)


def _entity(kind: str, *key: str) -> NamedNode:
    """A stable address for something that has a name but no official ID."""
    digest = hashlib.sha256("\n".join(key).encode()).hexdigest()[:16]
    return ct(f"{kind}-{digest}")


def _concept_triples(
    study: NamedNode, relation: str, terms: Iterable[MeshTerm]
) -> Iterator[Triple]:
    for term in terms:
        concept = NamedNode(MESH + term.id)
        yield study, ct(relation), concept
        yield concept, _TYPE, _CONCEPT
        yield concept, _LABEL, Literal(term.label)


def _named_triples(
    study: NamedNode, relation: str, class_name: str, entity: NamedNode, label: str
) -> Iterator[Triple]:
    yield study, ct(relation), entity
    yield entity, _TYPE, ct(class_name)
    yield entity, _LABEL, Literal(label)


def study_triples(study: Study) -> Iterator[Triple]:
    """Every fact we hold about one study. Missing values produce no triple at all."""
    node = NamedNode(STUDY + study.nct_id)
    yield node, _TYPE, ct("Study")
    yield node, ct("nctId"), Literal(study.nct_id)
    yield node, _LABEL, Literal(study.title)
    yield node, ct("sourceHash"), Literal(study.source_hash())
    yield node, ct("hasStatus"), ct(f"status-{study.status}")
    for phase in study.phases:
        yield node, ct("hasPhase"), ct(f"phase-{phase}")

    for condition in study.conditions:
        label = condition.lower()
        yield from _named_triples(
            node, "studiesCondition", "Condition", _entity("condition", label), label
        )
    for item in study.interventions:
        label = item.name.lower()
        # The other names are part of the key. Many trials have an arm called just "placebo". If
        # they shared one entity, one trial's "dapagliflozin placebo" would rename it for all.
        entity = _entity("intervention", item.type, label, *sorted(item.other_names))
        yield from _named_triples(node, "usesIntervention", "Intervention", entity, label)
        yield entity, ct("interventionType"), ct(f"type-{item.type}")
        for other in item.other_names:
            yield entity, _ALT_LABEL, Literal(other.lower())
    yield from _concept_triples(node, "conditionConcept", study.condition_concepts)
    yield from _concept_triples(node, "conditionAncestor", study.condition_ancestors)
    yield from _concept_triples(node, "interventionConcept", study.intervention_concepts)
    yield from _concept_triples(node, "interventionAncestor", study.intervention_ancestors)

    if study.lead_sponsor:
        sponsor = _entity("organization", study.lead_sponsor)
        yield from _named_triples(node, "leadSponsor", "Organization", sponsor, study.lead_sponsor)
    for country in sorted({site.country for site in study.locations if site.country}):
        yield from _named_triples(
            node, "hasSiteIn", "Country", _entity("country", country), country
        )

    if study.sex is not None:
        yield node, ct("acceptsSex"), Literal(study.sex.value)
    if study.min_age_years is not None:
        yield node, ct("minAgeYears"), Literal(str(study.min_age_years), datatype=_DECIMAL)
    if study.max_age_years is not None:
        yield node, ct("maxAgeYears"), Literal(str(study.max_age_years), datatype=_DECIMAL)
    if study.enrollment is not None:
        yield node, ct("enrollment"), Literal(study.enrollment)
    if study.start_date is not None:
        yield node, ct("startDate"), Literal(study.start_date.isoformat(), datatype=_DATE)


class GraphStore:
    def __init__(self, store: Store) -> None:
        self._store = store

    @classmethod
    def open(cls, path: Path) -> Self:
        path.mkdir(parents=True, exist_ok=True)
        return cls(Store(str(path)))

    @classmethod
    def open_read_only(cls, path: Path) -> Self:
        return cls(Store.read_only(str(path)))

    def rebuild(self, ontology: Path, studies: Iterable[Study], fingerprint: str) -> int:
        """Replace the whole graph. Returns the number of distinct triples."""
        self._store.clear()
        self._store.bulk_load(path=str(ontology), format=RdfFormat.TURTLE)
        self._store.bulk_extend(
            Quad(*triple) for study in studies for triple in study_triples(study)
        )
        # Written last: if the build stops halfway, the graph is recognisably incomplete.
        self._store.add(
            Quad(NamedNode(ONTOLOGY_IRI), ct("sourceFingerprint"), Literal(fingerprint))
        )
        self._store.flush()
        return len(self._store)

    def count(self) -> int:
        return len(self._store)

    def select(self, sparql: str) -> list[tuple[str, ...]]:
        """Run a SELECT query and return each row as plain strings."""
        solutions = self._store.query(PREFIXES + sparql)
        if not isinstance(solutions, QuerySolutions):
            raise TypeError("only SELECT queries are supported")
        return [tuple(value.value for value in solution) for solution in solutions]

    @property
    def fingerprint(self) -> str | None:
        """Which version of the trial data this graph was built from. None if incomplete."""
        rows = self.select(f"SELECT ?f WHERE {{ <{ONTOLOGY_IRI}> ct:sourceFingerprint ?f }}")
        return rows[0][0] if rows else None
