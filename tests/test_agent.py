import asyncio
from typing import Any

import pytest
from conftest import USAGE, ScriptedModel

from ctie.agent.evidence import build_evidence
from ctie.agent.graph import TrialAgent
from ctie.agent.llm import InvalidOutputError, ModelUnavailableError
from ctie.agent.schemas import AgentResult, DraftAnswer, QueryPlan, Usage
from ctie.models import Outcome
from ctie.retrieval.search import Passage, TrialSearch

type Searches = list[tuple[str, list[str] | None]]

DOWN = ModelUnavailableError("down")
BROKEN = InvalidOutputError("not JSON", USAGE)


def ask(search: TrialSearch, question: str, *replies: dict[str, Any] | Exception) -> AgentResult:
    model = ScriptedModel(*replies)
    result = asyncio.run(TrialAgent(search, model, passages=4, list_size=2).ask(question))
    assert not model.replies, "the agent made fewer calls than expected"
    return result


def plan(route: str, query: str | None = None, **filters: Any) -> dict[str, Any]:
    return {"route": route, "filters": filters, "semantic_query": query}


def claim(quote: str, evidence_id: str = "E1") -> dict[str, Any]:
    citation = {"evidence_id": evidence_id, "quote": quote}
    return {"answerable": True, "claims": [{"text": "It does.", "citations": [citation]}]}


@pytest.fixture
def searched(search: TrialSearch, monkeypatch: pytest.MonkeyPatch) -> Searches:
    """Every (text, trials) search by meaning that the agent asks for."""
    seen: Searches = []
    find = search.find_passages_in

    def spy(searches: Searches, limit: int) -> list[Passage]:
        seen.extend(searches)
        return find(searches, limit)

    monkeypatch.setattr(search, "find_passages_in", spy)
    return seen


HYBRID = plan("hybrid", "inclusion criteria HbA1c", nct_ids=["NCT00000001"])
GOOD = claim("“hba1c  >= 7%”")  # curly quotes, case and spacing differ; the words do not
BAD = claim("HbA1c >= 9%")


def test_lists_need_one_call_and_come_from_the_graph(search: TrialSearch) -> None:
    result = ask(search, "How many phase 3 trials?", plan("structured", phases=["PHASE3"]))
    assert (result.outcome, result.total_matches, result.usage.llm_calls) == ("answered", 5, 1)
    assert result.answer.startswith("5 trials match. The newest 2 are:")
    assert [citation.nct_id for citation in result.citations] == ["NCT00000005", "NCT00000004"]


def test_hybrid_answers_are_cited_and_stay_inside_the_filters(search: TrialSearch) -> None:
    result = ask(search, "Who can join?", HYBRID, GOOD)
    assert (result.route, result.outcome) == ("hybrid", "answered")
    assert result.answer == "It does. [E1]"
    assert {citation.nct_id for citation in result.citations} == {"NCT00000001"}
    assert result.retrieved == ["NCT00000001"]
    assert result.usage == Usage(llm_calls=2, input_tokens=200, output_tokens=20)


def test_semantic_uses_no_filters(search: TrialSearch) -> None:
    result = ask(search, "Which need HbA1c?", plan("semantic", "HbA1c criteria"), GOOD)
    assert (result.route, result.total_matches) == ("semantic", None)


@pytest.mark.parametrize(
    "everyday",
    [
        plan("semantic", "puffer"),
        plan("hybrid", "puffer", statuses=["RECRUITING"]),
        plan("hybrid", "puffer", interventions=["Puffer"]),  # not a name in the data
    ],
)
def test_the_medical_wording_is_searched_too(
    search: TrialSearch, everyday: dict[str, Any], searched: Searches
) -> None:
    medical = everyday | {"record_text": "Salbutamol for asthma"}
    ask(search, "Does a puffer help?", medical, {"answerable": False})
    assert {"Does a puffer help?", "Salbutamol for asthma"} < {text for text, _ in searched}


def test_evidence_says_what_each_trial_measures(search: TrialSearch) -> None:
    study = search.get_trials(["NCT00000001"])["NCT00000001"].model_copy(
        update={
            "brief_summary": "word " * 500,
            "primary_outcomes": (Outcome(measure="Change in HbA1c", time_frame="24 weeks"),),
        }
    )
    passage = search.find_passages("HbA1c", 1, ["NCT00000001"])[0]
    overview = build_evidence([passage], {"NCT00000001": study})[-1].text
    assert "Primary outcomes: Change in HbA1c (time frame: 24 weeks)" in overview
    assert "Phase: PHASE3" in overview
    assert len(overview) < 1_000  # a long summary is cut


def test_a_made_up_quote_gets_one_retry_that_explains_the_problem(search: TrialSearch) -> None:
    model = ScriptedModel(HYBRID, BAD, GOOD)
    result = asyncio.run(TrialAgent(search, model).ask("Who can join?"))
    assert result.outcome == "answered"
    assert "these words are not in E1" in model.prompts[2]


@pytest.mark.parametrize(
    "replies",
    [
        (BAD, BAD),
        (claim("HbA1c >= 7%", "E99"), claim("7%")),  # unknown source, then a trivial quote
        (BROKEN, {"answerable": True, "claims": []}),
        (DOWN,),  # no second try: the client has already retried
    ],
)
def test_unverified_answers_are_never_shown(
    search: TrialSearch, replies: tuple[dict[str, Any] | Exception, ...]
) -> None:
    result = ask(search, "Who can join?", HYBRID, *replies)
    assert result.outcome == "evidence_only"
    assert "It does" not in result.answer
    assert result.citations[0].nct_id == "NCT00000001"


def test_the_model_may_say_the_evidence_is_not_enough(search: TrialSearch) -> None:
    result = ask(search, "What colour is the pill?", HYBRID, {"answerable": False})
    assert (result.outcome, result.citations) == ("insufficient_evidence", [])


def test_no_matches_is_stated_plainly(search: TrialSearch) -> None:
    for route in ("structured", "hybrid"):
        filters = {"conditions": ["asthma"], "phases": ["EARLY_PHASE1"]}
        result = ask(search, "?", plan(route, "x", **filters))
        assert (result.outcome, result.total_matches) == ("no_results", 0)
        assert "conditions = asthma; phases = EARLY_PHASE1" in result.answer


def test_a_wrong_name_does_not_hide_the_right_trial(search: TrialSearch) -> None:
    """Trial 1 needs HbA1c but is not an asthma trial, so the plan's filters exclude it."""
    wrong = plan("hybrid", "HbA1c", conditions=["asthma"], nct_ids=["NCT00000001"])
    result = ask(search, "Which need HbA1c?", wrong, GOOD)
    assert (result.outcome, result.total_matches) == ("answered", 0)
    assert result.retrieved == ["NCT00000001"]
    assert "No trial matches every filter" in result.notes[0]


def test_a_name_that_matches_very_few_trials_is_searched_exactly(
    search: TrialSearch, searched: Searches
) -> None:
    for drug, exact in (("salbutamol", True), ("metformin", False)):
        searched.clear()
        named = plan("hybrid", "side effects", interventions=[drug])
        result = ask(search, f"Side effects of {drug}?", named, {"answerable": False})
        scopes = [nct_ids for _, nct_ids in searched]
        assert None in scopes  # the names never limit the whole search
        assert (["NCT00000003"] in scopes) == exact, result.total_matches


def test_naming_a_trial_reads_it_instead_of_listing_it(search: TrialSearch) -> None:
    listed = plan("structured", nct_ids=["NCT00000001"])
    result = ask(search, "What does NCT00000001 need?", listed, {"answerable": False})
    assert (result.route, result.retrieved) == ("hybrid", ["NCT00000001"])


def test_facts_are_never_relaxed(search: TrialSearch) -> None:
    named = plan("hybrid", "inhaler", conditions=["asthma"], phases=["PHASE3"])
    result = ask(search, "Phase 3 asthma inhaler?", named, {"answerable": False})
    phase_3 = ask(search, "Phase 3?", plan("structured", phases=["PHASE3"]))
    assert result.retrieved
    assert set(result.retrieved) <= set(phase_3.retrieved)


def test_out_of_scope_stops_early(search: TrialSearch) -> None:
    assert ask(search, "Best pizza?", plan("out_of_scope")).outcome == "out_of_scope"


def test_unknown_names_are_searched_by_meaning_and_the_reader_is_told(search: TrialSearch) -> None:
    result = ask(
        search,
        "Phase 3 moon sickness trials",
        plan("structured", conditions=["Moon sickness"], phases=["PHASE3"]),
        {"answerable": False},
    )
    assert (result.route, result.total_matches) == ("hybrid", 5)
    assert "Moon sickness" in result.notes[0]


def test_trial_numbers_in_the_question_are_always_used(search: TrialSearch) -> None:
    result = ask(search, "Tell me about nct00000003", plan("semantic", "trial"), DOWN)
    assert result.applied_filters.nct_ids == ["NCT00000003"]
    assert result.retrieved == ["NCT00000003"]


def test_planning_failures_fall_back_to_search_by_meaning(search: TrialSearch) -> None:
    retried = ask(search, "asthma", BROKEN, plan("out_of_scope"))
    assert retried.outcome == "out_of_scope"
    fallback = ask(search, "asthma", BROKEN, BROKEN, {"answerable": False})
    assert (fallback.route, fallback.outcome) == ("semantic", "insufficient_evidence")
    assert ask(search, "asthma", DOWN).outcome == "evidence_only"


def test_plans_correct_small_contradictions() -> None:
    assert QueryPlan.model_validate(plan("hybrid", "x")).route == "semantic"
    assert QueryPlan.model_validate(plan("semantic", "x", phases=["PHASE1"])).route == "hybrid"


def test_claims_must_have_citations() -> None:
    with pytest.raises(ValueError, match="citations"):
        DraftAnswer.model_validate({"answerable": True, "claims": [{"text": "x", "citations": []}]})


def test_cost() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000)
    assert usage.cost_usd(0.30, 2.50) == pytest.approx(0.55)
