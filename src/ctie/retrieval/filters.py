"""The exact filters a search can use, and the SPARQL that applies them."""

from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from ctie.models import InterventionType, Phase, RecruitmentStatus, Sex

type Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=200)]
type NctId = Annotated[
    str,
    BeforeValidator(lambda value: value.strip().upper() if isinstance(value, str) else value),
    StringConstraints(pattern=r"^NCT\d{8}$"),
]
type Match = Literal["all", "any"]


class TrialFilters(BaseModel):
    """Different fields are combined with AND. An empty field means "no restriction"."""

    model_config = ConfigDict(extra="forbid")

    nct_ids: list[NctId] = Field(default=[], max_length=50)
    conditions: list[Name] = Field(
        default=[], max_length=10, description="Diseases, e.g. 'Diabetes Mellitus, Type 2'."
    )
    conditions_match: Match = Field(
        default="all", description="'all': every condition must be studied. 'any': at least one."
    )
    interventions: list[Name] = Field(
        default=[], max_length=10, description="Treatments, e.g. 'Metformin'."
    )
    interventions_match: Match = "all"
    intervention_types: list[InterventionType] = []
    phases: list[Phase] = Field(default=[], description="A trial in any of these phases.")
    statuses: list[RecruitmentStatus] = []
    countries: list[Name] = Field(default=[], max_length=20)
    sponsors: list[Name] = Field(default=[], max_length=10)
    age_from_years: float | None = Field(
        default=None, ge=0, le=120, description="Trials that accept someone this old or older."
    )
    age_to_years: float | None = Field(
        default=None, ge=0, le=120, description="Trials that accept someone this old or younger."
    )
    sex: Sex | None = Field(default=None, description="Trials open to this sex.")
    min_enrollment: int | None = Field(default=None, ge=0)
    start_year_from: int | None = Field(default=None, ge=1990, le=2100)
    start_year_to: int | None = Field(default=None, ge=1990, le=2100)

    @model_validator(mode="after")
    def _ranges_make_sense(self) -> Self:
        for low, high in (
            (self.age_from_years, self.age_to_years),
            (self.start_year_from, self.start_year_to),
        ):
            if low is not None and high is not None and low > high:
                raise ValueError("a range must start at or before its end")
        return self

    def is_empty(self) -> bool:
        ignored = {"conditions_match", "interventions_match"}
        return not self.model_dump(exclude_defaults=True, exclude=ignored)

    def facts_only(self) -> Self:
        """Keep the hard facts, such as phase and status. Drop conditions and interventions."""
        guesses: dict[str, list[str]] = {
            "conditions": [],
            "interventions": [],
            "intervention_types": [],
        }
        return self.model_copy(update=guesses)


class TermMatch(BaseModel):
    """What a name such as "type 2 diabetes" was matched to in the graph."""

    term: str
    method: Literal["label", "alias", "text", "none"]
    concept_id: str | None = None
    concept_label: str | None = None
    # Graph addresses of entities whose own text contains the term.
    text_iris: frozenset[str] = Field(default=frozenset(), exclude=True)

    @property
    def found(self) -> bool:
        return self.method != "none"


class MatchedTerms(BaseModel):
    conditions: list[TermMatch] = []
    interventions: list[TermMatch] = []
    countries: list[TermMatch] = []
    sponsors: list[TermMatch] = []

    def all(self) -> list[TermMatch]:
        return [*self.conditions, *self.interventions, *self.countries, *self.sponsors]


def _values(variable: str, iris: Iterable[str]) -> str:
    return f"VALUES ?{variable} {{ {' '.join(f'<{iri}>' for iri in sorted(iris))} }}"


def _enum_values(variable: str, prefix: str, members: Iterable[str]) -> str:
    return f"VALUES ?{variable} {{ {' '.join(f'ct:{prefix}-{member}' for member in members)} }}"


def _linked_to(relation: str, iris: Iterable[str]) -> str:
    """Studies linked to any of these entities.

    The inner SELECT makes Oxigraph look these up first. Written as one flat pattern, it paired
    every study with every entity before filtering, and "cancer" took 35 seconds.
    """
    return f"{{ SELECT ?study WHERE {{ {_values('entity', iris)} ?study {relation} ?entity }} }}"


def _union(branches: list[str]) -> str:
    # With nothing to match, the query must return nothing, not everything.
    return " UNION ".join(f"{{ {branch} }}" for branch in branches) or "FILTER(false)"


def _condition_block(matches: list[TermMatch], number: int) -> str:
    branches = []
    concepts = [match.concept_id for match in matches if match.concept_id]
    if concepts:
        ids = " ".join(f"mesh:{concept}" for concept in concepts)
        branches.append(
            f"VALUES ?c{number} {{ {ids} }}"
            f" ?study (ct:conditionConcept|ct:conditionAncestor) ?c{number}"
        )
    for match in matches:
        if match.text_iris:
            text = _linked_to("ct:studiesCondition", match.text_iris)
            if match.concept_id:
                # Trust MeSH where a study has it. Use the sponsor's wording only to fill gaps.
                text += " FILTER NOT EXISTS { ?study ct:conditionConcept ?any }"
            branches.append(text)
    return _union(branches)


def _intervention_block(matches: list[TermMatch], number: int) -> str:
    """Nearly half of studies have no intervention MeSH term, so names always count too."""
    branches = []
    concepts = [match.concept_id for match in matches if match.concept_id]
    if concepts:
        ids = " ".join(f"mesh:{concept}" for concept in concepts)
        branches.append(
            f"VALUES ?i{number} {{ {ids} }}"
            f" ?study (ct:interventionConcept|ct:interventionAncestor) ?i{number}"
        )
    iris = frozenset[str]().union(*(match.text_iris for match in matches))
    if iris:
        branches.append(_linked_to("ct:usesIntervention", iris))
    return _union(branches)


def build_query(filters: TrialFilters, terms: MatchedTerms) -> str:
    """Compile filters to SPARQL.

    Nothing the user typed is pasted into the query. It only ever contains our own enum names,
    validated numbers and NCT IDs, and addresses that were looked up in the graph.
    """
    where = ["?study a ct:Study ; ct:nctId ?nctId ."]
    if filters.nct_ids:
        ids = " ".join(f'"{nct_id}"' for nct_id in filters.nct_ids)
        where.append(f"VALUES ?nctId {{ {ids} }}")
    if filters.phases:
        where.append(
            _enum_values("phase", "phase", filters.phases) + " ?study ct:hasPhase ?phase ."
        )
    if filters.statuses:
        where.append(
            _enum_values("status", "status", filters.statuses) + " ?study ct:hasStatus ?status ."
        )
    if filters.intervention_types:
        where.append(
            _enum_values("kind", "type", filters.intervention_types)
            + " ?study ct:usesIntervention/ct:interventionType ?kind ."
        )

    for matches, mode, block in (
        (terms.conditions, filters.conditions_match, _condition_block),
        (terms.interventions, filters.interventions_match, _intervention_block),
    ):
        if matches:
            groups = [matches] if mode == "any" else [[match] for match in matches]
            where += [block(group, number) for number, group in enumerate(groups)]

    for matches, relation in (
        (terms.countries, "ct:hasSiteIn"),
        (terms.sponsors, "ct:leadSponsor"),
    ):
        if matches:
            iris = frozenset[str]().union(*(match.text_iris for match in matches))
            where.append(_linked_to(relation, iris))

    # An age limit that is not stated leaves the variable unbound, which means "no limit".
    if filters.age_from_years is not None:
        where.append("OPTIONAL { ?study ct:maxAgeYears ?maxAge }")
        where.append(f"FILTER(!BOUND(?maxAge) || ?maxAge >= {filters.age_from_years:.4f})")
    if filters.age_to_years is not None:
        where.append("OPTIONAL { ?study ct:minAgeYears ?minAge }")
        where.append(f"FILTER(!BOUND(?minAge) || ?minAge <= {filters.age_to_years:.4f})")
    if filters.sex is not None and filters.sex != Sex.ALL:
        where.append(f'?study ct:acceptsSex ?sex . FILTER(?sex IN ("ALL", "{filters.sex}"))')
    if filters.min_enrollment is not None:
        where.append(
            f"?study ct:enrollment ?enrollment . FILTER(?enrollment >= {filters.min_enrollment})"
        )
    if filters.start_year_from is not None or filters.start_year_to is not None:
        where.append("?study ct:startDate ?start .")
    if filters.start_year_from is not None:
        where.append(f"FILTER(YEAR(?start) >= {filters.start_year_from})")
    if filters.start_year_to is not None:
        where.append(f"FILTER(YEAR(?start) <= {filters.start_year_to})")

    body = "\n  ".join(where)
    # NCT IDs are handed out in order, so this puts the newest trials first.
    return f"SELECT DISTINCT ?nctId WHERE {{\n  {body}\n}} ORDER BY DESC(?nctId)"
