from pathlib import Path
from typing import Any

import pytest
from conftest import RawFactory

from ctie.evaluation.benchmark import (
    BenchmarkQuestion,
    Spec,
    build_answer_keys,
    load_questions,
    raw_matches,
)

QUESTIONS = Path(__file__).parents[1] / "evaluation" / "questions.jsonl"


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"phases": ["PHASE3"], "statuses": ["RECRUITING"]}, True),
        ({"phases": ["PHASE1"]}, False),
        ({"conditions": [{"mesh": "Diabetes Mellitus", "pattern": "x"}]}, True),
        ({"conditions": [{"mesh": "Asthma", "pattern": "diabetes"}]}, False),  # MeSH is trusted
        ({"age": [10, 12]}, False),
        ({"age": [60, 99]}, True),
        ({"sex": "FEMALE", "min_enrollment": 120}, True),
        ({"min_enrollment": 121}, False),
        ({"years": [2024, 2024]}, True),
        ({"countries": ["France"]}, False),
    ],
)
def test_raw_matches(make_raw: RawFactory, spec: dict[str, Any], expected: bool) -> None:
    assert raw_matches(make_raw(), Spec.model_validate(spec)) is expected


def test_an_empty_answer_key_is_an_error_unless_expected(make_raw: RawFactory) -> None:
    question = BenchmarkQuestion(
        id="S1", category="structured", split="dev", question="?", spec=Spec(phases=["PHASE4"])
    )
    with pytest.raises(ValueError, match="S1"):
        build_answer_keys([question], [make_raw()])
    assert question.spec is not None
    question.spec.expect_empty = True
    assert build_answer_keys([question], [make_raw()]) == {"S1": set()}


def test_the_question_file_is_complete() -> None:
    questions = load_questions(QUESTIONS)
    assert len(questions) == len({q.id for q in questions}) == 150
    for question in questions:
        exact = question.category in ("structured", "multi_condition")
        assert (question.spec is not None) == exact
        assert bool(question.gold and question.answer_key) != exact
