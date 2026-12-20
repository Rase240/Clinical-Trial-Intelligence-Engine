"""The web service. Run it with `ctie serve`, then open /docs."""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import version

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from ctie.agent.graph import TrialAgent
from ctie.agent.llm import GeminiModel, LanguageModel, ModelUnavailableError
from ctie.api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    Health,
    PassageHit,
    SearchRequest,
    SearchResponse,
    TrialHit,
    TrialResponse,
    UsageReport,
)
from ctie.config import Settings
from ctie.retrieval.filters import MatchedTerms, NctId
from ctie.retrieval.search import IndexNotReadyError, Passage, TrialSearch, open_search

log = structlog.get_logger(__name__)


@dataclass
class Services:
    """What the endpoints need. `problem` says why search is not available, if it is not."""

    search: TrialSearch | None = None
    agent: TrialAgent | None = None
    problem: str | None = None


def open_services(settings: Settings) -> Services:
    try:
        search = open_search(settings)
    except IndexNotReadyError as error:
        log.error("search_not_ready", reason=str(error))
        return Services(problem=str(error))
    model: LanguageModel
    try:
        model = GeminiModel(settings)
    except ModelUnavailableError as error:
        log.warning("questions_disabled", reason=str(error))
        return Services(search=search)
    agent = TrialAgent(search, model, settings.evidence_passages, settings.list_size)
    return Services(search=search, agent=agent)


def create_app(settings: Settings, services: Services | None = None) -> FastAPI:
    """Tests pass in ready-made services. Otherwise they are opened when the server starts."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or open_services(settings)
        yield

    app = FastAPI(
        title="Clinical Trial Intelligence Engine",
        version=version("ctie"),
        description=(
            "Finds clinical trials and answers questions about them, citing the source records. "
            "It covers a snapshot of selected trials, and does not give medical advice."
        ),
        lifespan=lifespan,
        responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    _add_error_handling(app)

    def get_search(request: Request) -> TrialSearch:
        found: Services = request.app.state.services
        if found.search is None:
            raise HTTPException(503, found.problem or "search is not ready")
        return found.search

    # Plain `def` endpoints run in a worker thread, so slow disk work does not block others.
    @app.post("/v1/search", tags=["trials"])
    def search_trials(body: SearchRequest, request: Request) -> SearchResponse:
        """Find trials by exact filters, by meaning, or both. Makes no Gemini call."""
        search = get_search(request)
        matching: list[str] | None = None
        terms = MatchedTerms()
        if not body.filters.is_empty():
            result = search.filter_trials(body.filters)
            matching, terms = result.nct_ids, result.terms

        passages: list[Passage] = []
        if body.query is None:
            nct_ids = (matching or [])[: body.limit]
        else:
            # Ask for spare passages, because several may come from the same trial.
            passages = search.find_passages(body.query, body.limit * 2, matching)
            nct_ids = list(dict.fromkeys(p.chunk.nct_id for p in passages))[: body.limit]
        studies = search.get_trials(nct_ids)
        return SearchResponse(
            total_matches=None if matching is None else len(matching),
            matched_terms=terms.all(),
            trials=[
                TrialHit.from_study(
                    studies[nct_id],
                    [
                        PassageHit(
                            section=p.chunk.section, text=p.chunk.text, similarity=p.similarity
                        )
                        for p in passages
                        if p.chunk.nct_id == nct_id
                    ],
                )
                for nct_id in nct_ids
            ],
            snapshot_date=search.snapshot_date,
        )

    @app.post("/v1/ask", tags=["questions"])
    async def ask(body: AskRequest, request: Request) -> AskResponse:
        """Answer a question in plain English, with a citation for every claim."""
        search = get_search(request)
        agent: TrialAgent | None = request.app.state.services.agent
        if agent is None:
            raise HTTPException(503, "questions need a Gemini key: set GOOGLE_API_KEY")
        started = time.perf_counter()
        result = await agent.ask(body.question)
        usage = result.usage
        report = UsageReport(
            **usage.model_dump(),
            latency_ms=round((time.perf_counter() - started) * 1000),
            estimated_cost_usd=usage.cost_usd(settings.llm_input_price, settings.llm_output_price),
        )
        log.info("answered", outcome=result.outcome, route=result.route, **report.model_dump())
        return AskResponse(
            **result.model_dump(exclude={"usage"}),
            usage=report,
            snapshot_date=search.snapshot_date,
            request_id=request.state.request_id,
        )

    @app.get("/v1/trials/{nct_id}", tags=["trials"], responses={404: {"model": ErrorResponse}})
    def get_trial(nct_id: NctId, request: Request) -> TrialResponse:
        """The full stored record of one trial."""
        search = get_search(request)
        study = search.get_trials([nct_id]).get(nct_id)
        if study is None:
            raise HTTPException(404, f"{nct_id} is not in this snapshot")
        return TrialResponse(trial=study, url=study.url, snapshot_date=search.snapshot_date)

    @app.get("/health/live", tags=["health"])
    def live() -> Health:
        """Is the process running?"""
        return Health(status="ok")

    @app.get("/health/ready", tags=["health"])
    def ready(request: Request) -> Health:
        """Are the data stores loaded and in step with each other?"""
        search = get_search(request)
        questions = request.app.state.services.agent is not None
        return Health(status="ok", questions_enabled=questions, snapshot_date=search.snapshot_date)

    return app


def _add_error_handling(app: FastAPI) -> None:
    """Give every request an ID and one log line, and every error the same shape."""

    def error(request: Request, status: int, code: str, message: str) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "")
        body = ErrorResponse(code=code, message=message, request_id=request_id)
        return JSONResponse(body.model_dump(), status_code=status)

    @app.middleware("http")
    async def trace(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=request.state.request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # The details go to the log. The caller gets nothing that could leak internals.
            log.exception("request_crashed", path=request.url.path)
            response = error(request, 500, "internal_error", "something went wrong on our side")
        # Questions can contain health details, so their text is never logged.
        log.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=round((time.perf_counter() - started) * 1000),
        )
        response.headers["X-Request-ID"] = request.state.request_id
        structlog.contextvars.unbind_contextvars("request_id")
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in exc.errors()
        ]
        return error(request, 422, "invalid_request", "; ".join(problems))

    @app.exception_handler(StarletteHTTPException)
    async def refused(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 503: "not_ready"}
        return error(
            request, exc.status_code, codes.get(exc.status_code, "request_failed"), exc.detail
        )
