"""Request and response shapes. FastAPI builds the /docs page from these."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ctie.agent.schemas import Citation, Outcome, Route, Usage
from ctie.models import Phase, RecruitmentStatus, Section, Study
from ctie.retrieval.filters import TermMatch, TrialFilters


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "reducing the fear of falling",
                "filters": {"conditions": ["Parkinson Disease"], "statuses": ["COMPLETED"]},
                "limit": 5,
            }
        },
    )

    query: str | None = Field(default=None, min_length=2, max_length=500)
    filters: TrialFilters = Field(default_factory=TrialFilters)
    limit: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def _asks_for_something(self) -> Self:
        if self.query is None and self.filters.is_empty():
            raise ValueError("give a query, a filter, or both")
        return self


class PassageHit(BaseModel):
    section: Section
    text: str
    similarity: float


class TrialHit(BaseModel):
    nct_id: str
    title: str
    status: RecruitmentStatus
    phases: tuple[Phase, ...]
    conditions: tuple[str, ...]
    url: str
    passages: list[PassageHit]

    @classmethod
    def from_study(cls, study: Study, passages: list[PassageHit]) -> Self:
        return cls(
            nct_id=study.nct_id,
            title=study.title,
            status=study.status,
            phases=study.phases,
            conditions=study.conditions,
            url=study.url,
            passages=passages,
        )


class SearchResponse(BaseModel):
    total_matches: int | None = Field(
        description="Trials passing the filters. Null when no filter was used."
    )
    matched_terms: list[TermMatch]
    trials: list[TrialHit]
    snapshot_date: str


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {"question": "How many Phase 3 asthma trials are recruiting in Spain?"}
        },
    )

    question: str = Field(min_length=3, max_length=500)


class UsageReport(Usage):
    latency_ms: int
    estimated_cost_usd: float


class AskResponse(BaseModel):
    answer: str
    outcome: Outcome
    route: Route
    applied_filters: TrialFilters
    matched_terms: list[TermMatch]
    total_matches: int | None
    citations: list[Citation]
    notes: list[str]
    snapshot_date: str
    usage: UsageReport
    request_id: str


class TrialResponse(BaseModel):
    trial: Study
    url: str
    snapshot_date: str


class Health(BaseModel):
    status: Literal["ok"]
    questions_enabled: bool | None = None
    snapshot_date: str | None = None


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str
