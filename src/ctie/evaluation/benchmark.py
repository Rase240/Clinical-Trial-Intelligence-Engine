"""The benchmark questions, and the answer keys for the exact ones.

Answer keys for lists and counts come from plain Python over the raw downloaded files. They share
no code with our cleaning step, graph or SPARQL. Otherwise the system would mark its own homework.
"""

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ctie.retrieval.filters import TrialFilters

type Raw = Mapping[str, Any]
type Category = Literal["structured", "multi_condition", "semantic", "hybrid", "multi_trial"]

_YEARS_PER_UNIT = {
    "year": 1,
    "month": 1 / 12,
    "week": 7 / 365.25,
    "day": 1 / 365.25,
    "hour": 1 / 8766,
    "minute": 1 / 525960,
}


class Term(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mesh: str
    pattern: str = Field(description="Regular expression for the sponsor's own wording.")


class Spec(BaseModel):
    """A hand-written description of exactly which trials answer a question."""

    model_config = ConfigDict(extra="forbid")

    conditions: list[Term] = []
    interventions: list[Term] = []
    match: Literal["all", "any"] = "all"  # applies to conditions
    phases: list[str] = []
    statuses: list[str] = []
    countries: list[str] = []
    intervention_types: list[str] = []
    sponsor: str | None = None
    age: tuple[float, float] | None = None
    sex: str | None = None
    min_enrollment: int | None = None
    years: tuple[int, int] | None = None
    expect_empty: bool = False

    def as_filters(self) -> TrialFilters:
        """The ideal plan for this question, used to test retrieval without Gemini."""
        return TrialFilters.model_validate(
            {
                "conditions": [term.mesh for term in self.conditions],
                "conditions_match": self.match,
                "interventions": [term.mesh for term in self.interventions],
                "phases": self.phases,
                "statuses": self.statuses,
                "countries": self.countries,
                "intervention_types": self.intervention_types,
                "sponsors": [self.sponsor] if self.sponsor else [],
                "age_from_years": self.age[0] if self.age else None,
                "age_to_years": self.age[1] if self.age else None,
                "sex": self.sex,
                "min_enrollment": self.min_enrollment,
                "start_year_from": self.years[0] if self.years else None,
                "start_year_to": self.years[1] if self.years else None,
            }
        )


class BenchmarkQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    split: Literal["dev", "test"]
    question: str
    # Exact questions have a spec. The others have known trials and a short written answer.
    spec: Spec | None = None
    gold: list[str] = []
    answer_key: str = ""
    filters: TrialFilters = Field(default_factory=TrialFilters)
    semantic_query: str | None = None


def load_questions(path: Path) -> list[BenchmarkQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [BenchmarkQuestion.model_validate_json(line) for line in lines if line.strip()]


def _years(age: str | None) -> float | None:
    if not age:
        return None
    number, unit = age.split()
    return int(number) * _YEARS_PER_UNIT[unit.lower().rstrip("s")]


def _has_term(term: Term, module: Raw, names: list[str], always_use_names: bool) -> bool:
    labels = {entry["term"] for key in ("meshes", "ancestors") for entry in module.get(key, [])}
    if term.mesh in labels:
        return True
    use_names = always_use_names or not module.get("meshes")
    return use_names and any(re.search(term.pattern, name, re.IGNORECASE) for name in names)


def raw_matches(raw: Raw, spec: Spec) -> bool:
    """Does this raw API record fit the spec?"""
    protocol = raw["protocolSection"]
    derived = raw.get("derivedSection", {})
    design = protocol.get("designModule", {})
    status = protocol["statusModule"]
    eligibility = protocol.get("eligibilityModule", {})
    arms = protocol.get("armsInterventionsModule", {}).get("interventions", [])
    sites = protocol.get("contactsLocationsModule", {}).get("locations", [])

    checks = []
    if spec.conditions:
        names = protocol.get("conditionsModule", {}).get("conditions", [])
        module = derived.get("conditionBrowseModule", {})
        found = [_has_term(term, module, names, False) for term in spec.conditions]
        checks.append(any(found) if spec.match == "any" else all(found))
    if spec.interventions:
        names = [name for arm in arms for name in (arm["name"], *arm.get("otherNames", []))]
        module = derived.get("interventionBrowseModule", {})
        # Nearly half of the records have no intervention MeSH term, so names always count.
        checks.append(all(_has_term(term, module, names, True) for term in spec.interventions))
    if spec.phases:
        checks.append(bool(set(spec.phases) & set(design.get("phases", []))))
    if spec.statuses:
        checks.append(status["overallStatus"] in spec.statuses)
    if spec.countries:
        checks.append(bool(set(spec.countries) & {site.get("country") for site in sites}))
    if spec.intervention_types:
        checks.append(bool(set(spec.intervention_types) & {arm["type"] for arm in arms}))
    if spec.sponsor:
        sponsor = protocol["sponsorCollaboratorsModule"]["leadSponsor"]["name"]
        checks.append(spec.sponsor.lower() in sponsor.lower())
    if spec.age:
        low = _years(eligibility.get("minimumAge"))
        high = _years(eligibility.get("maximumAge"))
        checks.append((low is None or low <= spec.age[1]) and (high is None or high >= spec.age[0]))
    if spec.sex:
        checks.append(eligibility.get("sex") in ("ALL", spec.sex))
    if spec.min_enrollment is not None:
        count = design.get("enrollmentInfo", {}).get("count")
        checks.append(count is not None and count >= spec.min_enrollment)
    if spec.years:
        start = status.get("startDateStruct", {}).get("date")
        checks.append(start is not None and spec.years[0] <= int(start[:4]) <= spec.years[1])
    return all(checks)


def build_answer_keys(
    questions: list[BenchmarkQuestion], raw_studies: Iterable[Raw]
) -> dict[str, set[str]]:
    """The correct set of trials for each question that has a spec."""
    specs = {question.id: question.spec for question in questions if question.spec}
    keys: dict[str, set[str]] = {question_id: set() for question_id in specs}
    for raw in raw_studies:
        nct_id = raw["protocolSection"]["identificationModule"]["nctId"]
        for question_id, spec in specs.items():
            if raw_matches(raw, spec):
                keys[question_id].add(nct_id)
    for question_id, spec in specs.items():
        # Matching nothing against nothing looks like a pass, so catch it here.
        if bool(keys[question_id]) == spec.expect_empty:
            raise ValueError(f"{question_id}: answer key has {len(keys[question_id])} trials")
    return keys
