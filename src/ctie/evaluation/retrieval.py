"""Measure search on its own, without Gemini.

Each question is run with its ideal plan, so this shows the best the search step can do. How often
Gemini finds that plan is measured separately, in `answers.py`.
"""

import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence

from pydantic import BaseModel

from ctie.evaluation.benchmark import BenchmarkQuestion
from ctie.retrieval.search import TrialSearch

PASSAGES = 20
TOP = 5


class RetrievalScore(BaseModel):
    question_id: str
    category: str
    split: str
    top: list[str]
    hit: bool
    # The best position of a correct trial, as 1/position. 0 means it was not found.
    reciprocal_rank: float
    # For known trials: how many are in the top five. For lists: how many are found at all.
    recall: float
    precision: float | None = None  # only known when the full answer is known
    exact: bool | None = None
    ms: float


def _trials_by_meaning(
    search: TrialSearch, query: str, nct_ids: list[str] | None = None
) -> list[str]:
    passages = search.find_passages(query, PASSAGES, nct_ids)
    return list(dict.fromkeys(passage.chunk.nct_id for passage in passages))


def with_ideal_plan(search: TrialSearch, question: BenchmarkQuestion) -> list[str]:
    """What the finished system does: filters, then meaning, as the question needs."""
    if question.spec:
        return search.filter_trials(question.spec.as_filters()).nct_ids
    nct_ids = None
    if not question.filters.is_empty():
        nct_ids = search.filter_trials(question.filters).nct_ids
    return _trials_by_meaning(search, question.semantic_query or question.question, nct_ids)


def with_meaning_only(search: TrialSearch, question: BenchmarkQuestion) -> list[str]:
    """What plain vector search would do: no filters, just the question."""
    return _trials_by_meaning(search, question.question)


def score_question(
    question: BenchmarkQuestion, found: Sequence[str], key: set[str], ms: float
) -> RetrievalScore:
    correct = key if question.spec else set(question.gold)
    top = list(found[:TOP])
    ranks = [rank for rank, nct_id in enumerate(found, start=1) if nct_id in correct]
    if not correct:  # a question whose right answer is "none"
        clean = not found
        return RetrievalScore(
            question_id=question.id,
            category=question.category,
            split=question.split,
            top=top,
            hit=clean,
            reciprocal_rank=float(clean),
            recall=1.0,
            precision=float(clean),
            exact=clean,
            ms=ms,
        )
    considered = set(found) if question.spec else set(top)
    return RetrievalScore(
        question_id=question.id,
        category=question.category,
        split=question.split,
        top=top,
        hit=bool(correct & set(top)),
        reciprocal_rank=1 / ranks[0] if ranks else 0.0,
        recall=len(correct & considered) / len(correct),
        precision=len(correct & considered) / max(1, len(considered)) if question.spec else None,
        exact=considered == correct if question.spec else None,
        ms=ms,
    )


def evaluate_retrieval(
    search: TrialSearch,
    questions: list[BenchmarkQuestion],
    keys: dict[str, set[str]],
    method: Callable[[TrialSearch, BenchmarkQuestion], list[str]],
) -> list[RetrievalScore]:
    scores = []
    for question in questions:
        started = time.perf_counter()
        found = method(search, question)
        ms = (time.perf_counter() - started) * 1000
        scores.append(score_question(question, found, keys.get(question.id, set()), ms))
    return scores


def percent(values: Sequence[float]) -> str:
    return f"{100 * statistics.fmean(values):.1f}%" if values else "-"


def retrieval_table(scores: list[RetrievalScore]) -> str:
    """A Markdown table with one row per kind of question."""
    groups: defaultdict[str, list[RetrievalScore]] = defaultdict(list)
    for score in scores:
        groups[score.category].append(score)
    groups["all"] = scores
    lines = [
        "| Questions | Count | Top-5 hit rate | Mean reciprocal rank | Recall | Precision "
        "| Exact set | Median ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, group in groups.items():
        precision = [s.precision for s in group if s.precision is not None]
        exact = [float(s.exact) for s in group if s.exact is not None]
        cells = [
            name.replace("_", " "),
            str(len(group)),
            percent([s.hit for s in group]),
            f"{statistics.fmean(s.reciprocal_rank for s in group):.2f}",
            percent([s.recall for s in group]),
            percent(precision) if name != "all" else "-",
            percent(exact) if name != "all" else "-",
            f"{statistics.median(s.ms for s in group):.0f}",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)
