from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from ctie.retrieval.filters import TrialFilters
from ctie.retrieval.search import TrialSearch

type Ids = Callable[..., set[int]]


@pytest.fixture
def ids(search: TrialSearch) -> Ids:
    def run(**filters: Any) -> set[int]:
        found = search.filter_trials(TrialFilters.model_validate(filters)).nct_ids
        assert len(found) == len(set(found))
        return {int(nct_id.removeprefix("NCT")) for nct_id in found}

    return run


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, {1, 2, 3, 4, 5}),
        ({"nct_ids": ["nct00000002"]}, {2}),
        ({"phases": ["PHASE2"]}, {2}),
        ({"phases": ["PHASE2", "PHASE3"]}, {1, 2, 3, 4, 5}),
        ({"phases": ["PHASE3"], "statuses": ["COMPLETED"]}, {2}),
        ({"countries": ["USA"]}, {3}),
        ({"countries": ["USA", "France"]}, {1, 2, 3, 4, 5}),
        ({"sponsors": ["acme"]}, {1, 2, 3, 4, 5}),
        ({"sex": "MALE"}, {1, 2, 4, 5}),
        ({"min_enrollment": 50}, {1, 3, 4, 5}),
        ({"start_year_to": 2020}, {3}),
        ({"start_year_from": 2020}, {1, 2, 4, 5}),
        ({"intervention_types": ["DEVICE"]}, set()),
    ],
)
def test_simple_filters(ids: Ids, filters: dict[str, Any], expected: set[int]) -> None:
    assert ids(**filters) == expected


def test_a_broad_condition_finds_narrower_ones(ids: Ids) -> None:
    assert ids(conditions=["Diabetes Mellitus"]) == {1, 2, 5}


def test_the_sponsors_wording_fills_in_for_missing_mesh_terms(ids: Ids) -> None:
    assert 4 in ids(conditions=["Diabetes"])
    # Trial 4 says "Type2 Diabetes". The others taught us that this means the MeSH term.
    assert ids(conditions=["Diabetes Mellitus, Type 2"]) == {1, 2, 4, 5}


def test_mesh_terms_are_trusted_over_wording(ids: Ids) -> None:
    # Trial 3 mentions type 2 diabetes in its wording, but its MeSH term says asthma only.
    assert 3 not in ids(conditions=["Type 2 Diabetes"])


def test_all_and_any(ids: Ids) -> None:
    both = ["asthma", "type 2 diabetes"]
    assert ids(conditions=both) == {5}
    assert ids(conditions=both, conditions_match="any") == {1, 2, 3, 4, 5}


def test_drugs_match_by_other_names(ids: Ids) -> None:
    assert ids(interventions=["ventolin"]) == {3}
    assert ids(interventions=["ventolin", "metformin"]) == set()


def test_placebos_do_not_share_their_other_names(ids: Ids) -> None:
    assert ids(interventions=["metformin"]) == {1, 4, 5}


def test_a_missing_age_limit_means_no_limit(ids: Ids) -> None:
    assert ids(age_from_years=70, age_to_years=70) == {1, 2, 4, 5}
    assert ids(age_from_years=0, age_to_years=17) == {3}
    assert ids(age_from_years=17, age_to_years=18) == {1, 2, 3, 4, 5}


def test_unknown_names_match_nothing_and_say_so(search: TrialSearch) -> None:
    result = search.filter_trials(TrialFilters(conditions=["Moon sickness"]))
    assert result.nct_ids == []
    assert not result.terms.conditions[0].found


def test_text_from_the_user_never_reaches_the_query(search: TrialSearch) -> None:
    attack = '"} UNION { ?study a ct:Study ; ct:nctId ?nctId'
    assert search.filter_trials(TrialFilters(sponsors=[attack])).nct_ids == []


def test_synonyms_are_learned_from_the_data(search: TrialSearch) -> None:
    match = search.filter_trials(TrialFilters(conditions=["type 2 diabetes"])).terms.conditions[0]
    assert (match.method, match.concept_id) == ("alias", "D003924")


def test_one_trial_cannot_fill_every_place(search: TrialSearch) -> None:
    query = "asthma salbutamol ventolin no type 2 diabetes"

    def count(per_trial: int) -> int:
        passages = search.find_passages(query, limit=15, per_trial=per_trial)
        return sum(passage.chunk.nct_id == "NCT00000003" for passage in passages)

    assert count(per_trial=1) == 1
    assert count(per_trial=3) == 3


def test_passages_stay_within_the_given_trials(search: TrialSearch) -> None:
    only = search.find_passages("diabetes trial", limit=3, nct_ids=["NCT00000003"], per_trial=1)
    assert len(only) == 3  # one trial, so the limit per trial is lifted
    assert {passage.chunk.nct_id for passage in only} == {"NCT00000003"}
    assert search.find_passages("diabetes", limit=3, nct_ids=[]) == []


@pytest.mark.parametrize(
    "filters",
    [{"nct_ids": ["12"]}, {"age_from_years": 9, "age_to_years": 2}, {"phases": ["9"]}, {"x": 1}],
)
def test_bad_filters_are_rejected(filters: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TrialFilters.model_validate(filters)


def test_merged_searches_stay_inside_their_trials(search: TrialSearch) -> None:
    one = [("inclusion", ["NCT00000003"]), ("exclusion", ["NCT00000003"])]
    passages = search.find_passages_in(one, limit=4)
    # With a single trial to look in, the limit of two passages per trial does not apply.
    assert len(passages) > 2
    assert {passage.chunk.nct_id for passage in passages} == {"NCT00000003"}
    assert len({passage.chunk.chunk_id for passage in passages}) == len(passages)

    everywhere = search.find_passages_in([("inclusion", None), ("exclusion", None)], limit=15)
    assert max(Counter(passage.chunk.nct_id for passage in everywhere).values()) == 2
