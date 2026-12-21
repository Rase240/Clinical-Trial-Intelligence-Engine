"""The agent: a LangGraph state machine that turns a question into a cited answer."""

import asyncio
import operator
import re
from typing import Annotated, Any, Literal, TypedDict

import structlog
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from ctie.agent.evidence import build_evidence, cite, find_problems, record_facts, render_answer
from ctie.agent.llm import InvalidOutputError, LanguageModel, ModelUnavailableError
from ctie.agent.prompts import ANSWER_SYSTEM, PLAN_SYSTEM, answer_prompt, retry_note
from ctie.agent.schemas import (
    AgentResult,
    Citation,
    DraftAnswer,
    Evidence,
    Outcome,
    QueryPlan,
    Usage,
)
from ctie.retrieval.filters import MatchedTerms, TrialFilters
from ctie.retrieval.search import TrialSearch

log = structlog.get_logger(__name__)

MAX_ANSWER_ATTEMPTS = 2
_NCT_ID = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    """A shared notebook. Each step reads what it needs and returns only what it changed."""

    question: str
    plan: QueryPlan
    model_down: bool
    terms: MatchedTerms
    matching: list[str] | None  # None means "no filter was used", [] means "nothing matched"
    searches: list[tuple[str, list[str] | None]]  # what to look for, and in which trials
    evidence: list[Evidence]
    draft: DraftAnswer | None
    problems: list[str]
    attempts: int
    answer: str
    outcome: Outcome
    citations: list[Citation]
    # These two add up from step to step instead of being replaced.
    notes: Annotated[list[str], operator.add]
    usage: Annotated[Usage, operator.add]


class TrialAgent:
    def __init__(
        self, search: TrialSearch, model: LanguageModel, passages: int = 8, list_size: int = 10
    ) -> None:
        self._search = search
        self._model = model
        self._passages = passages
        self._list_size = list_size
        self._graph = self._build()

    async def ask(self, question: str) -> AgentResult:
        state = await self._graph.ainvoke(
            {"question": question, "attempts": 0, "notes": [], "usage": Usage()}
        )
        plan: QueryPlan = state["plan"]
        matching = state.get("matching")
        evidence = state.get("evidence")
        retrieved = matching if evidence is None else [item.nct_id for item in evidence]
        return AgentResult(
            answer=state["answer"],
            outcome=state["outcome"],
            route=plan.route,
            applied_filters=plan.filters,
            matched_terms=state.get("terms", MatchedTerms()).all(),
            total_matches=None if matching is None else len(matching),
            citations=state.get("citations", []),
            notes=state["notes"],
            usage=state["usage"],
            retrieved=list(dict.fromkeys(retrieved or [])),
        )

    def _build(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("plan", self._plan)
        graph.add_node("decline", self._decline)
        graph.add_node("graph_search", self._graph_search)
        graph.add_node("no_results", self._no_results)
        graph.add_node("list_trials", self._list_trials)
        graph.add_node("vector_search", self._vector_search)
        graph.add_node("generate", self._generate)
        graph.add_node("finish", self._finish)
        graph.add_node("evidence_only", self._evidence_only)

        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", self._after_plan)
        graph.add_conditional_edges("graph_search", self._after_graph_search)
        graph.add_conditional_edges("vector_search", self._after_vector_search)
        graph.add_conditional_edges("generate", self._after_generate)
        for last in ("decline", "no_results", "list_trials", "finish", "evidence_only"):
            graph.add_edge(last, END)
        return graph.compile()

    # ------------------------------------------------------------ which step comes next

    @staticmethod
    def _after_plan(state: AgentState) -> Literal["decline", "vector_search", "graph_search"]:
        match state["plan"].route:
            case "out_of_scope":
                return "decline"
            case "semantic":
                return "vector_search"
            case _:
                return "graph_search"

    @staticmethod
    def _after_graph_search(
        state: AgentState,
    ) -> Literal["no_results", "list_trials", "vector_search"]:
        if state["plan"].route == "structured":
            return "list_trials" if state["matching"] else "no_results"
        return "vector_search" if state["searches"] else "no_results"

    @staticmethod
    def _after_vector_search(state: AgentState) -> Literal["generate", "evidence_only"]:
        # If planning already failed after several tries, do not make the user wait for more.
        return "evidence_only" if state["model_down"] else "generate"

    @staticmethod
    def _after_generate(state: AgentState) -> Literal["finish", "generate", "evidence_only"]:
        if state["draft"] is not None and not state["problems"]:
            return "finish"
        # No draft and no problems means the service is down, so asking again will not help.
        if state["problems"] and state["attempts"] < MAX_ANSWER_ATTEMPTS:
            return "generate"
        return "evidence_only"

    # ------------------------------------------------------------------------- the steps

    async def _call[T: BaseModel](
        self, schema: type[T], system: str, user: str
    ) -> tuple[T | None, list[str], Usage]:
        """One model call. Returns the reply, or the reason it was unusable."""
        try:
            reply, usage = await self._model.generate(schema, system, user)
        except InvalidOutputError as error:
            return None, [f"The reply did not fit the schema: {error}"], error.usage
        except ModelUnavailableError:
            return None, [], Usage(llm_calls=1, failed_calls=1)
        return reply, [], usage

    async def _plan(self, state: AgentState) -> AgentState:
        question = state["question"]
        prompt = f"Question: {question}"
        plan, problems, usage = await self._call(QueryPlan, PLAN_SYSTEM, prompt)
        if plan is None and problems:
            prompt += retry_note(problems)
            plan, _, retry_usage = await self._call(QueryPlan, PLAN_SYSTEM, prompt)
            usage += retry_usage

        model_down = plan is None and not problems
        notes = []
        if plan is None:
            plan = QueryPlan(route="semantic", semantic_query=question[:500])
            notes.append("The question could not be analysed, so it was searched by meaning only.")
        plan = _with_trial_numbers(plan, question)
        log.info(
            "planned",
            route=plan.route,
            filters=describe_filters(plan.filters),
            query=plan.semantic_query,
        )
        return {"plan": plan, "model_down": model_down, "usage": usage, "notes": notes}

    async def _graph_search(self, state: AgentState) -> AgentState:
        plan = state["plan"]
        lookup = asyncio.to_thread(self._search.filter_trials, plan.filters)
        if plan.route == "hybrid" and plan.filters != plan.filters.facts_only():
            # Both lists are needed, and neither depends on the other.
            result, scope = await asyncio.gather(lookup, self._trials_fitting_facts(plan.filters))
        else:
            result = await lookup
            scope = result.nct_ids
        unknown = [
            match.term
            for match in (*result.terms.conditions, *result.terms.interventions)
            if not match.found
        ]
        if not unknown:
            found: AgentState = {"matching": result.nct_ids, "terms": result.terms}
            if plan.route == "hybrid":
                found |= await self._choose_searches(plan, result.nct_ids, scope, state["question"])
            return found

        # A name we cannot match exactly can still be searched by meaning. Say that we did so.
        if plan.route == "structured":
            scope = await self._trials_fitting_facts(plan.filters)
        filters = plan.filters.model_copy(
            update={
                "conditions": [c for c in plan.filters.conditions if c not in unknown],
                "interventions": [i for i in plan.filters.interventions if i not in unknown],
            }
        )
        query = "; ".join([*unknown, plan.semantic_query or state["question"]])[:500]
        changes: AgentState = {
            "plan": QueryPlan(
                route="hybrid",
                filters=filters,
                semantic_query=query,
                record_text=plan.record_text,
            ),
            "matching": None,
            "terms": MatchedTerms(),
            "notes": [
                f'"{term}" is not a name in this data, so it was searched by meaning instead.'
                for term in unknown
            ],
        }
        if not filters.is_empty():
            result = await asyncio.to_thread(self._search.filter_trials, filters)
            changes["matching"] = result.nct_ids
            changes["terms"] = result.terms
        chosen = await self._choose_searches(
            changes["plan"], changes["matching"], scope, state["question"]
        )
        changes["notes"] += chosen.pop("notes", [])
        return changes | chosen

    async def _trials_fitting_facts(self, filters: TrialFilters) -> list[str] | None:
        """The trials that fit the facts alone. None when there are no facts to go by."""
        facts = filters.facts_only()
        if facts.is_empty():
            return None
        return (await asyncio.to_thread(self._search.filter_trials, facts)).nct_ids

    async def _choose_searches(
        self,
        plan: QueryPlan,
        matching: list[str] | None,
        scope: list[str] | None,
        question: str,
    ) -> AgentState:
        """Search every trial that fits the facts in the plan (`scope`), whatever names it has.

        A phase or a status is a fact. The name of a condition is a guess at how the sponsor
        described it, and one wrong guess would hide the right trial completely. The texts that
        we search with carry the names already.

        A filter that matches only a few trials is different: it has probably found the very drug
        that the question names, and search by meaning is poor at rare names. Those trials are
        searched on their own as well.
        """
        scopes = [scope]
        if matching and matching != scope and len(matching) <= self._passages // 2:
            scopes.append(matching)
        searches = [
            (query, nct_ids)
            for nct_ids in scopes
            if nct_ids != []
            for query in _phrasings(plan, question)
        ]
        notes = []
        if matching == [] and searches:
            notes.append(
                "No trial matches every filter, so the conditions and treatments were "
                "searched by meaning instead."
            )
        return {"searches": searches, "notes": notes}

    async def _vector_search(self, state: AgentState) -> AgentState:
        everywhere = [(query, None) for query in _phrasings(state["plan"], state["question"])]
        searches = state.get("searches") or everywhere
        passages = await asyncio.to_thread(self._search.find_passages_in, searches, self._passages)
        nct_ids = list({passage.chunk.nct_id for passage in passages})
        studies = await asyncio.to_thread(self._search.get_trials, nct_ids)
        return {"evidence": build_evidence(passages, studies)}

    async def _generate(self, state: AgentState) -> AgentState:
        prompt = answer_prompt(state["question"], state["evidence"])
        if state.get("problems"):
            prompt += retry_note(state["problems"])
        draft, problems, usage = await self._call(DraftAnswer, ANSWER_SYSTEM, prompt)
        if draft is not None and draft.answerable:
            problems = find_problems(draft, state["evidence"])
        attempt = state["attempts"] + 1
        if problems:
            log.info("draft_rejected", attempt=attempt, problems=problems)
        return {"draft": draft, "problems": problems, "attempts": attempt, "usage": usage}

    async def _finish(self, state: AgentState) -> AgentState:
        draft = state["draft"]
        assert draft is not None  # _after_generate only comes here with a draft
        if not draft.answerable:
            return {
                "answer": "The trials found do not answer this question.",
                "outcome": "insufficient_evidence",
            }
        sources = {item.evidence_id: item for item in state["evidence"]}
        matching = state.get("matching")
        used = len({item.nct_id for item in state["evidence"]})
        notes = []
        if matching is not None and len(matching) > used:
            notes.append(
                f"{len(matching):,} trials match every filter. "
                f"This answer uses only the {used} trials closest in meaning to the question."
            )
        return {
            "answer": render_answer(draft),
            "outcome": "answered",
            "citations": [
                cite(sources[citation.evidence_id], citation.quote)
                for claim in draft.claims
                for citation in claim.citations
            ],
            "notes": notes,
        }

    async def _list_trials(self, state: AgentState) -> AgentState:
        """Lists and counts come straight from the graph, so there is nothing to invent."""
        matching = state["matching"] or []
        shown = matching[: self._list_size]
        studies = await asyncio.to_thread(self._search.get_trials, shown)
        lines = [f"{len(matching):,} {'trial matches' if len(matching) == 1 else 'trials match'}."]
        if len(matching) > len(shown):
            lines[0] += f" The newest {len(shown)} are:"
        citations = []
        for number, nct_id in enumerate(shown, start=1):
            study = studies[nct_id]
            lines.append(f"- {nct_id}: {study.title} [E{number}]")
            citations.append(
                Citation(
                    evidence_id=f"E{number}",
                    nct_id=nct_id,
                    title=study.title,
                    section="record",
                    quote="; ".join(record_facts(study).splitlines()[:3]),
                    url=study.url,
                )
            )
        return {"answer": "\n".join(lines), "outcome": "answered", "citations": citations}

    async def _no_results(self, state: AgentState) -> AgentState:
        used = describe_filters(state["plan"].filters)
        return {
            "answer": f"No trials in this snapshot match: {used}.",
            "outcome": "no_results",
        }

    async def _decline(self, state: AgentState) -> AgentState:
        return {
            "answer": (
                "I can only answer questions about the clinical trials in this database, "
                "such as which trials exist, who can join them, and what they measure."
            ),
            "outcome": "out_of_scope",
        }

    async def _evidence_only(self, state: AgentState) -> AgentState:
        """The safe fallback: real sources, and no generated text."""
        best: dict[str, Evidence] = {}
        for item in state["evidence"]:
            best.setdefault(item.nct_id, item)
        lines = ["I could not produce a verified answer. These trials look most relevant:"]
        lines += [f"- {item.nct_id}: {item.title} [{item.evidence_id}]" for item in best.values()]
        return {
            "answer": "\n".join(lines),
            "outcome": "evidence_only",
            "citations": [cite(item, " ".join(item.text.split())[:200]) for item in best.values()],
        }


def _phrasings(plan: QueryPlan, question: str) -> list[str]:
    """The planner's phrase, the user's own words, and the medical wording of the question. Each
    finds trials that the others miss."""
    texts = [plan.semantic_query or question, question, plan.record_text or question]
    return list(dict.fromkeys(text[:500] for text in texts))


def _with_trial_numbers(plan: QueryPlan, question: str) -> QueryPlan:
    """Trial numbers are easy to find exactly, so do not rely on the model to copy them."""
    found = sorted({number.upper() for number in _NCT_ID.findall(question)})
    if not found or plan.route == "out_of_scope":
        return plan
    filters = TrialFilters.model_validate(plan.filters.model_dump() | {"nct_ids": found[:50]})
    # Someone who names a trial wants to know what is in it, not to see it listed.
    return plan.model_copy(update={"filters": filters, "route": "hybrid"})


def describe_filters(filters: TrialFilters) -> str:
    used = filters.model_dump(
        mode="json", exclude_defaults=True, exclude={"conditions_match", "interventions_match"}
    )
    parts = []
    for name, value in used.items():
        shown = ", ".join(map(str, value)) if isinstance(value, list) else value
        parts.append(f"{name.replace('_', ' ')} = {shown}")
    return "; ".join(parts) or "no filters"
