import asyncio
from pathlib import Path
from typing import Any

import pytest
from conftest import ScriptedModel

from ctie.agent.graph import TrialAgent
from ctie.agent.llm import ModelUnavailableError
from ctie.config import Settings
from ctie.evaluation.answers import AnswerScore, answers_table, evaluate_answers
from ctie.evaluation.benchmark import BenchmarkQuestion
from ctie.evaluation.retrieval import evaluate_retrieval, retrieval_table, with_ideal_plan
from ctie.retrieval.search import TrialSearch

LIST = BenchmarkQuestion.model_validate(
    {
        "id": "S1",
        "category": "structured",
        "split": "dev",
        "question": "Which trials are phase 2?",
        "spec": {"phases": ["PHASE2"]},
    }
)
OPEN = BenchmarkQuestion.model_validate(
    {
        "id": "X1",
        "category": "semantic",
        "split": "dev",
        "question": "salbutamol?",
        "gold": ["NCT00000003"],
        "answer_key": "Yes.",
    }
)
KEYS = {"S1": {"NCT00000002"}}
LIST_PLAN = {"route": "structured", "filters": {"phases": ["PHASE2"]}}
OPEN_PLAN = {"route": "semantic", "semantic_query": "salbutamol"}
ANSWER = {
    "answerable": True,
    "claims": [{"text": "Yes.", "citations": [{"evidence_id": "E1", "quote": "Drug: Salbutamol"}]}],
}


def run(
    search: TrialSearch, settings: Settings, path: Path, model: list[Any], judge: list[Any]
) -> list[AnswerScore]:
    agent = TrialAgent(search, ScriptedModel(*model))
    grader = ScriptedModel(*judge)
    return asyncio.run(
        evaluate_answers(agent, grader, settings, [LIST, OPEN], KEYS, path, pause_seconds=0)
    )


def test_retrieval_scores(search: TrialSearch) -> None:
    good = evaluate_retrieval(search, [LIST, OPEN], KEYS, with_ideal_plan)
    assert [(s.hit, s.recall, s.exact) for s in good] == [(True, 1.0, True), (True, 1.0, None)]
    wrong_key = {"S1": {"NCT00000001", "NCT00000002"}}
    score = evaluate_retrieval(search, [LIST], wrong_key, with_ideal_plan)[0]
    assert (score.hit, score.recall, score.precision, score.exact) == (True, 0.5, 1.0, False)
    assert "| all | 2 | 100.0% |" in retrieval_table(good)


def test_answers_are_scored_saved_and_not_run_twice(
    search: TrialSearch, settings: Settings, tmp_path: Path
) -> None:
    path = tmp_path / "answers.jsonl"
    grade = {"correct": True, "unsupported_claims": [1], "reason": "fine"}
    scores = run(search, settings, path, [LIST_PLAN, OPEN_PLAN, ANSWER], [grade])
    assert [score.correct for score in scores] == [True, True]
    assert [score.unsupported for score in scores] == [0, 1]
    assert all(score.route_correct and score.hit and score.cost_usd > 0 for score in scores)
    assert "0.0% of 1 claims" in answers_table(scores)
    assert run(search, settings, path, [], []) == scores  # no model calls the second time


def test_wrong_and_ungraded_answers(
    search: TrialSearch, settings: Settings, tmp_path: Path
) -> None:
    wrong_plan = {"route": "structured", "filters": {"phases": ["PHASE3"]}}
    down = ModelUnavailableError("down")
    scores = run(search, settings, tmp_path / "a.jsonl", [wrong_plan, OPEN_PLAN, ANSWER], [down])
    assert [score.correct for score in scores] == [False, None]
    assert "2 questions, 1 graded" in answers_table(scores)
    assert "between" in answers_table(scores) and "(1 answers not graded)" in answers_table(scores)


def test_ungraded_answers_are_graded_later_without_asking_again(
    search: TrialSearch, settings: Settings, tmp_path: Path
) -> None:
    path = tmp_path / "answers.jsonl"
    down = ModelUnavailableError("daily limit")
    first = run(search, settings, path, [LIST_PLAN, OPEN_PLAN, ANSWER], [down])
    assert [score.correct for score in first] == [True, None]
    assert run(search, settings, path, [], [down]) == first  # still down: nothing changes

    grade = {"correct": True, "unsupported_claims": [], "reason": "fine"}
    later = run(search, settings, path, [], [grade])  # only the judge is called
    assert [score.correct for score in later] == [True, True]
    assert (later[1].answer, later[1].latency_ms) == (first[1].answer, first[1].latency_ms)
    assert run(search, settings, path, [], []) == later


def test_an_outage_is_not_scored_as_a_wrong_answer(
    search: TrialSearch, settings: Settings, tmp_path: Path
) -> None:
    path = tmp_path / "answers.jsonl"
    down = ModelUnavailableError("busy")
    with pytest.raises(ModelUnavailableError, match="1 questions"):
        run(search, settings, path, [LIST_PLAN, OPEN_PLAN, down], [])
    grade = {"correct": True, "unsupported_claims": [], "reason": "fine"}
    later = run(search, settings, path, [OPEN_PLAN, ANSWER], [grade])
    assert [score.correct for score in later] == [True, True]
