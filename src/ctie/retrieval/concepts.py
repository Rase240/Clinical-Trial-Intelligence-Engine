"""Match the words people use ("type 2 diabetes") to entities in the graph."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from ctie.retrieval.filters import MatchedTerms, TermMatch, TrialFilters
from ctie.stores.graph import MESH, GraphStore

# Letters and digits are separate words, so "Type2 Diabetes" equals "Type 2 Diabetes".
_WORD = re.compile(r"[^\W\d_]+|\d+")
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_ABBREVIATION = re.compile(r"^(?P<name>.{5,}?)\s*\((?P<short>[\w-]{2,10})\)$")

# A learned alias must point at one concept most of the time, or it is too vague to trust.
_MIN_ALIAS_SHARE = 0.6
_MIN_ALIAS_LEAD = 2.0
# Stricter rule for using an alias to search the wording of studies that have no MeSH terms.
_MIN_SYNONYM_SHARE = 0.8
_MIN_SYNONYM_STUDIES = 3

_COUNTRY_ALIASES = {
    "us": "united states",
    "usa": "united states",
    "u.s.": "united states",
    "america": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "u.k.": "united kingdom",
    "great britain": "united kingdom",
    "england": "united kingdom",
    "korea": "south korea",
    "czech republic": "czechia",
}


def _words(text: str) -> tuple[str, ...]:
    """Lower-case words in sorted order, so "Diabetes Mellitus, Type 2" equals any reordering."""
    words = (word.casefold() for word in _WORD.findall(_POSSESSIVE.sub("", text)))
    return tuple(
        sorted(
            word[:-1] if len(word) > 3 and word.endswith("s") and word[-2] not in "sui" else word
            for word in words
        )
    )


class _Names:
    """Finds entities whose name contains every word of a search term."""

    def __init__(self, rows: list[tuple[str, ...]]) -> None:
        self._by_word: defaultdict[str, set[int]] = defaultdict(set)
        self._iris: list[str] = []
        for number, (iri, name) in enumerate(rows):
            self._iris.append(iri)
            for word in _words(name):
                self._by_word[word].add(number)

    def containing(self, words: tuple[str, ...]) -> frozenset[str]:
        if not words:
            return frozenset()
        numbers = set.intersection(*(self._by_word.get(word, set()) for word in words))
        return frozenset(self._iris[number] for number in numbers)


def _learn_abbreviations(
    names: Iterable[str], aliases: dict[tuple[str, ...], str]
) -> dict[tuple[str, ...], str]:
    """Names like "chronic kidney disease (ckd)" tell us what "ckd" stands for."""
    votes: defaultdict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for name in names:
        match = _ABBREVIATION.match(name)
        if match and (concept_id := aliases.get(_words(match["name"]))):
            votes[_words(match["short"])][concept_id] += 1
    return {short: counter.most_common(1)[0][0] for short, counter in votes.items()}


class _Vocabulary:
    """MeSH terms for conditions or interventions, plus the names sponsors use for them."""

    def __init__(self, graph: GraphStore, concept: str, ancestor: str, uses: str) -> None:
        self._labels: dict[str, str] = {}
        self._by_words: dict[tuple[str, ...], str] = {}
        for iri, label in graph.select(
            f"SELECT DISTINCT ?c ?l WHERE {{ ?s {concept}|{ancestor} ?c . ?c rdfs:label ?l }}"
        ):
            concept_id = iri.removeprefix(MESH)
            self._labels[concept_id] = label
            self._by_words[_words(label)] = concept_id

        names = graph.select(
            f"SELECT DISTINCT ?e ?l WHERE {{ ?s {uses} ?e . ?e rdfs:label|skos:altLabel ?l }}"
        )
        self.names = _Names(names)
        self._aliases: dict[tuple[str, ...], str] = {}
        self._synonyms: defaultdict[str, set[tuple[str, ...]]] = defaultdict(set)
        self._learn_aliases(graph, concept, uses)

    def _learn_aliases(self, graph: GraphStore, concept: str, uses: str) -> None:
        """Learn synonyms from the data itself.

        If most studies that say "copd" carry the same MeSH term, then "copd" means that term.
        """
        studies: defaultdict[tuple[str, ...], set[str]] = defaultdict(set)
        names: set[str] = set()
        for study, name in graph.select(
            f"SELECT ?s ?l WHERE {{ ?s {uses} ?e . ?e rdfs:label|skos:altLabel ?l }}"
        ):
            studies[_words(name)].add(study)
            names.add(name)
        concepts: defaultdict[str, set[str]] = defaultdict(set)
        for study, iri in graph.select(f"SELECT ?s ?c WHERE {{ ?s {concept} ?c }}"):
            concepts[study].add(iri.removeprefix(MESH))

        for words, using in studies.items():
            counts = Counter(concept_id for study in using for concept_id in concepts[study])
            top = counts.most_common(2)
            if not words or not top:
                continue
            concept_id, count = top[0]
            share = count / len(using)
            if share < _MIN_ALIAS_SHARE or (len(top) > 1 and count < _MIN_ALIAS_LEAD * top[1][1]):
                continue
            self._aliases[words] = concept_id
            if share >= _MIN_SYNONYM_SHARE and len(using) >= _MIN_SYNONYM_STUDIES:
                self._synonyms[concept_id].add(words)
        self._aliases = _learn_abbreviations(names, self._aliases) | self._aliases

    def match(self, term: str) -> TermMatch:
        words = _words(term)
        method = "label" if words in self._by_words else "alias"
        concept_id = self._by_words.get(words) or self._aliases.get(words)
        text_iris = self.names.containing(words)
        if concept_id is None:
            return TermMatch(term=term, method="text" if text_iris else "none", text_iris=text_iris)
        label = self._labels[concept_id]
        for synonym in (_words(label), *self._synonyms[concept_id]):
            text_iris |= self.names.containing(synonym)
        return TermMatch(
            term=term,
            method="label" if method == "label" else "alias",
            concept_id=concept_id,
            concept_label=label,
            text_iris=text_iris,
        )


class ConceptIndex:
    """Built once when the program starts, from what is in the graph."""

    def __init__(self, graph: GraphStore) -> None:
        self._conditions = _Vocabulary(
            graph, "ct:conditionConcept", "ct:conditionAncestor", "ct:studiesCondition"
        )
        self._interventions = _Vocabulary(
            graph, "ct:interventionConcept", "ct:interventionAncestor", "ct:usesIntervention"
        )
        self._countries = _Names(
            graph.select("SELECT ?e ?l WHERE { ?e a ct:Country ; rdfs:label ?l }")
        )
        self._sponsors = _Names(
            graph.select("SELECT ?e ?l WHERE { ?e a ct:Organization ; rdfs:label ?l }")
        )

    def match(self, filters: TrialFilters) -> MatchedTerms:
        def by_name(names: _Names, term: str, search: str) -> TermMatch:
            iris = names.containing(_words(search))
            return TermMatch(term=term, method="text" if iris else "none", text_iris=iris)

        return MatchedTerms(
            conditions=[self._conditions.match(term) for term in filters.conditions],
            interventions=[self._interventions.match(term) for term in filters.interventions],
            countries=[
                by_name(self._countries, term, _COUNTRY_ALIASES.get(term.casefold(), term))
                for term in filters.countries
            ],
            sponsors=[by_name(self._sponsors, term, term) for term in filters.sponsors],
        )
