"""Measure the whole system, including Gemini: answers, citations, speed and cost."""

import asyncio
import statistics
import time
from collections import Counter
from pathlib import Path

import structlog
from pydantic import BaseModel, Field

from ctie.agent.graph import TrialAgent
from ctie.agent.llm import InvalidOutputError, LanguageModel, ModelUnavailableError
from ctie.agent.schemas import Outcome, Route
from ctie.config import Settings
from ctie.evaluation.benchmark import BenchmarkQuestion
from ctie.evaluation.retrieval import TOP, percent

log = structlog.get_logger(__name__)

_JUDGE_SYSTEM = """\
You grade answers about clinical trials. You are strict and you use no outside knowledge.

correct: does the answer give the main facts in the reference answer, without contradicting it? \
Extra true detail is fine. Missing the main point, or answering about a different trial that does \
not fit the question, is not correct.

unsupported_claims: the numbers of the claims whose quotes do not support them. A claim is \
supported only if its quotes, read on their own together with the trial title, show that it is true.
"""


class Grade(BaseModel):
    correct: bool
    unsupported_claims: list[int] = []
    reason: str = Field(max_length=500)


class AnswerScore(BaseModel):
    question_id: str
    category: str
    split: str
    question: str
    answer: str
    outcome: Outcome
    route: Route
    route_correct: bool
    hit: bool
    correct: bool | None = Field(description="None when the judge could not be reached.")
    citations: int
    unsupported: int | None
    reason: str = ""
    latency_ms: int
    cost_usd: float
    llm_calls: int
    quotes: list[str] | None = Field(
        default=None, description="Saved so that an answer can be graded later."
    )


def _expected_route(question: BenchmarkQuestion) -> str:
    if question.spec:
        return "structured"
    return "semantic" if question.filters.is_empty() else "hybrid"


async def _judge(
    judge: LanguageModel, question: BenchmarkQuestion, answer: str, quotes: list[str]
) -> Grade | None:
    claims = answer.splitlines()
    numbered = "\n".join(f"{number}. {claim}" for number, claim in enumerate(claims, start=1))
    prompt = (
        f"Question: {question.question}\n\nReference answer ({', '.join(question.gold)}): "
        f"{question.answer_key}\n\nAnswer to grade, as numbered claims:\n{numbered}"
        "\n\nQuotes:\n" + "\n".join(quotes)
    )
    try:
        grade, _ = await judge.generate(Grade, _JUDGE_SYSTEM, prompt)
    except (ModelUnavailableError, InvalidOutputError) as error:
        log.warning("not_graded", question=question.id, error=str(error))
        return None
    return grade


async def score_answer(
    agent: TrialAgent,
    judge: LanguageModel,
    settings: Settings,
    question: BenchmarkQuestion,
    key: set[str],
) -> AnswerScore | None:
    """None means Gemini could not be reached, which says nothing about how good the system is."""
    started = time.perf_counter()
    result = await agent.ask(question.question)
    latency_ms = round((time.perf_counter() - started) * 1000)
    if result.usage.failed_calls:
        return None

    quotes = [f'[{c.evidence_id}] {c.title}: "{c.quote}"' for c in result.citations]
    correct: bool | None
    unsupported: int | None = 0
    reason = ""
    if question.spec:
        # Exact questions are compared with the key. No model is involved in the grading.
        found = set(result.retrieved) if result.route == "structured" else set()
        correct = found == key and result.outcome in ("answered", "no_results")
        hit = bool(set(result.retrieved[:TOP]) & key) if key else not result.retrieved
        reason = f"missed {len(key - found)}, extra {len(found - key)} of {len(key)}"
    else:
        hit = bool(set(result.retrieved[:TOP]) & set(question.gold))
        if result.outcome == "answered":
            grade = await _judge(judge, question, result.answer, quotes)
            correct = grade.correct if grade else None
            unsupported = len(set(grade.unsupported_claims)) if grade else None
            reason = grade.reason if grade else "not graded"
        else:
            correct, reason = False, f"outcome was {result.outcome}"

    return AnswerScore(
        question_id=question.id,
        category=question.category,
        split=question.split,
        question=question.question,
        answer=result.answer,
        outcome=result.outcome,
        route=result.route,
        route_correct=result.route == _expected_route(question),
        hit=hit,
        correct=correct,
        citations=len(result.citations),
        unsupported=unsupported,
        reason=reason,
        latency_ms=latency_ms,
        cost_usd=result.usage.cost_usd(settings.llm_input_price, settings.llm_output_price),
        llm_calls=result.usage.llm_calls,
        quotes=quotes,
    )


async def _grade_saved(
    judge: LanguageModel, question: BenchmarkQuestion, score: AnswerScore
) -> AnswerScore:
    """Grade an answer that was saved while the judge could not be reached."""
    grade = await _judge(judge, question, score.answer, score.quotes or [])
    if grade is None:
        return score
    return score.model_copy(
        update={
            "correct": grade.correct,
            "unsupported": len(set(grade.unsupported_claims)),
            "reason": grade.reason,
        }
    )


async def evaluate_answers(
    agent: TrialAgent,
    judge: LanguageModel,
    settings: Settings,
    questions: list[BenchmarkQuestion],
    keys: dict[str, set[str]],
    results_path: Path,
    pause_seconds: float,
) -> list[AnswerScore]:
    """One question at a time, saving each result, so a stopped run can carry on.

    Answers that were never graded are tried again. The file only grows: when a question
    appears twice, the later line counts.
    """
    done: dict[str, AnswerScore] = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            score = AnswerScore.model_validate_json(line)
            done[score.question_id] = score
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8", newline="\n") as file:
        for question in questions:
            saved = done.get(question.id)
            if saved is not None and saved.correct is not None:
                continue
            if saved is not None and saved.quotes is not None:
                score = await _grade_saved(judge, question, saved)
                if score.correct is None:
                    continue
            else:
                key = keys.get(question.id, set())
                answered = await score_answer(agent, judge, settings, question, key)
                if answered is None:
                    log.warning("not_answered", question=question.id)
                    continue
                score = answered
            done[question.id] = score
            file.write(score.model_dump_json() + "\n")
            file.flush()
            log.info("scored", question=question.id, correct=score.correct, ms=score.latency_ms)
            await asyncio.sleep(pause_seconds)
    missing = [question.id for question in questions if question.id not in done]
    if missing:
        raise ModelUnavailableError(
            f"Gemini could not be reached for {len(missing)} questions. The other answers are "
            "saved: run the same command again to finish."
        )
    return [done[question.id] for question in questions]


def answers_table(scores: list[AnswerScore]) -> str:
    """The headline numbers, next to the targets they were meant to reach."""
    graded = [s for s in scores if s.correct is not None]
    exact = ("structured", "multi_condition")
    written = [s for s in graded if s.outcome == "answered" and s.category not in exact]
    claims = sum(len(s.answer.splitlines()) for s in written)
    unsupported = sum(s.unsupported or 0 for s in written)
    latency = sorted(s.latency_ms / 1000 for s in scores)
    p95 = latency[min(len(latency) - 1, round(0.95 * len(latency)))]
    supported = f"{100 * (1 - unsupported / claims):.1f}% of {claims} claims" if claims else "-"
    right = sum(bool(s.correct) for s in graded)
    accuracy = percent([bool(s.correct) for s in graded])
    if ungraded := len(scores) - len(graded):
        # Which answers have a grade is not random, so their average alone would mislead.
        lowest, highest = right / len(scores), (right + ungraded) / len(scores)
        accuracy = f"between {lowest:.1%} and {highest:.1%} ({ungraded} answers not graded)"
    rows = [
        ("Top-5 hit rate", percent([s.hit for s in scores]), "89%"),
        ("Answer accuracy", accuracy, "91%"),
        ("Claims supported by their quotes", supported, "report it"),
        ("Right route chosen", percent([s.route_correct for s in scores]), "report it"),
        ("Mean latency", f"{statistics.fmean(latency):.2f} s", "about 2.4 s"),
        ("Median latency", f"{statistics.median(latency):.2f} s", "report it"),
        ("95th percentile latency", f"{p95:.2f} s", "report it"),
        (
            "Mean cost per question",
            f"${statistics.fmean(s.cost_usd for s in scores):.5f}",
            "under $0.003",
        ),
    ]
    lines = ["| Metric | Measured | Target |", "| --- | --- | --- |"]
    lines += [f"| {' | '.join(row)} |" for row in rows]
    counts = Counter(s.outcome for s in scores)
    outcomes = ", ".join(f"{name} {count}" for name, count in counts.items())
    lines += ["", f"{len(scores)} questions, {len(graded)} graded. Outcomes: {outcomes}."]
    return "\n".join(lines)
