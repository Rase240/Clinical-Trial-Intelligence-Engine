"""The data passed around by the agent. Gemini fills in QueryPlan and DraftAnswer."""

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from ctie.retrieval.filters import TermMatch, TrialFilters

type Route = Literal["structured", "semantic", "hybrid", "out_of_scope"]
type Outcome = Literal[
    "answered", "no_results", "insufficient_evidence", "evidence_only", "out_of_scope"
]


class QueryPlan(BaseModel):
    """How to look up the answer to a question."""

    route: Route = Field(
        description=(
            "structured: a list or count of trials, using only the filters. "
            "semantic: needs the text of trials, and no filter applies. "
            "hybrid: filters apply, and the text of the matching trials is needed too. "
            "out_of_scope: not a question about clinical trials."
        )
    )
    filters: TrialFilters = Field(default_factory=TrialFilters)
    semantic_query: str | None = Field(
        default=None,
        max_length=500,
        description="For semantic and hybrid: what the text should be about, as a short phrase.",
    )

    record_text: str | None = Field(
        default=None,
        description=(
            "For semantic and hybrid: one sentence that the record of the right trial might "
            "contain, in the medical words that sponsors use."
        ),
    )

    @model_validator(mode="after")
    def _route_fits_the_content(self) -> Self:
        """Correct small contradictions here, rather than paying for another model call."""
        if self.route in ("semantic", "hybrid"):
            if not self.semantic_query:
                raise ValueError(f"semantic_query is required for the {self.route} route")
            self.route = "semantic" if self.filters.is_empty() else "hybrid"
        return self


class DraftCitation(BaseModel):
    evidence_id: str = Field(description="For example E3.")
    quote: str = Field(
        description="Words copied exactly from that evidence, in one unbroken run of 3 to 30 words."
    )


class Claim(BaseModel):
    text: str = Field(min_length=1, description="One sentence of the answer.")
    citations: list[DraftCitation] = Field(min_length=1)


class DraftAnswer(BaseModel):
    """An answer as a list of sentences, each backed by evidence."""

    answerable: bool = Field(description="False if the evidence does not answer the question.")
    claims: list[Claim] = Field(default=[], max_length=12)


class Evidence(BaseModel):
    """One numbered source: either a passage of a trial or the facts from its record."""

    evidence_id: str
    nct_id: str
    title: str
    section: str
    text: str
    url: str


class Citation(BaseModel):
    """A source behind the answer, with the words that support it."""

    evidence_id: str
    nct_id: str
    title: str
    section: str
    quote: str
    url: str


class Usage(BaseModel):
    llm_calls: int = 0
    failed_calls: int = 0  # Gemini could not be reached, even after retries
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            llm_calls=self.llm_calls + other.llm_calls,
            failed_calls=self.failed_calls + other.failed_calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )

    def cost_usd(self, input_price: float, output_price: float) -> float:
        """Prices are in dollars per million tokens."""
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1e6


class AgentResult(BaseModel):
    answer: str
    outcome: Outcome
    route: Route
    applied_filters: TrialFilters
    matched_terms: list[TermMatch] = []
    total_matches: int | None = Field(
        default=None, description="Trials passing the filters. Null when no filter was used."
    )
    citations: list[Citation] = []
    notes: list[str] = Field(default=[], description="Anything the reader should know.")
    usage: Usage = Usage()
    # What was retrieved, kept for evaluation. The API does not return it.
    retrieved: list[str] = Field(default=[], exclude=True)
