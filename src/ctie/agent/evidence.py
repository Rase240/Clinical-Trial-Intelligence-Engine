"""Turn search results into numbered evidence, and check that answers really quote it."""

import re
import unicodedata

from ctie.agent.schemas import Citation, DraftAnswer, Evidence
from ctie.models import Study
from ctie.retrieval.search import Passage

_MIN_QUOTE_LENGTH = 8
_OUTCOMES = 5
_SUMMARY_WORDS = 80
_PLAIN = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)


def _few(values: list[str], limit: int) -> str:
    extra = f" and {len(values) - limit} more" if len(values) > limit else ""
    return "; ".join(values[:limit]) + extra


def _age(years: float | None, missing: str) -> str:
    if years is None:
        return missing
    return f"{years:g} years" if years >= 1 else f"{years * 12:.2g} months"


def record_facts(study: Study) -> str:
    """The structured part of a record, in words that a reader (or Gemini) can quote."""
    countries = sorted({site.country for site in study.locations if site.country})
    interventions = list(dict.fromkeys(item.name for item in study.interventions))
    lines = [
        f"Status: {study.status.replace('_', ' ').lower()}",
        f"Phase: {', '.join(phase.replace('_', ' ') for phase in study.phases) or 'not stated'}",
        f"Conditions: {_few(list(study.conditions), 8)}",
        f"Interventions: {_few(interventions, 8) or 'not stated'}",
        f"Enrollment: {study.enrollment} participants" if study.enrollment is not None else "",
        f"Ages: from {_age(study.min_age_years, 'no stated minimum')}"
        f" to {_age(study.max_age_years, 'no stated maximum')}",
        f"Sex: {study.sex.lower()}" if study.sex else "",
        f"Start date: {study.start_date}" if study.start_date else "",
        f"Sponsor: {study.lead_sponsor}" if study.lead_sponsor else "",
        f"Countries: {_few(countries, 12)} (sites: {len(study.locations)})" if countries else "",
    ]
    return "\n".join(line for line in lines if line)


def _overview(study: Study) -> str:
    """What a trial is for and what it measures, however little of it the search returned."""
    outcomes = [
        f"{item.measure} (time frame: {item.time_frame})" if item.time_frame else item.measure
        for item in study.primary_outcomes
    ]
    summary = study.brief_summary.split()
    lines = [
        f"Official title: {study.official_title}" if study.official_title else "",
        record_facts(study),
        f"Primary outcomes: {_few(outcomes, _OUTCOMES)}" if outcomes else "",
        f"Summary: {' '.join(summary[:_SUMMARY_WORDS])}" if summary else "",
    ]
    return "\n".join(line for line in lines if line)


def build_evidence(passages: list[Passage], studies: dict[str, Study]) -> list[Evidence]:
    """The passages found, then an overview of each trial they came from."""
    items = [
        (passage.chunk.nct_id, passage.chunk.section.value, passage.chunk.text)
        for passage in passages
    ]
    trials = dict.fromkeys(passage.chunk.nct_id for passage in passages)
    items += [(nct_id, "record", _overview(studies[nct_id])) for nct_id in trials]
    return [
        Evidence(
            evidence_id=f"E{number}",
            nct_id=nct_id,
            title=studies[nct_id].title,
            section=section,
            text=text,
            url=studies[nct_id].url,
        )
        for number, (nct_id, section, text) in enumerate(items, start=1)
    ]


def _normalise(text: str) -> str:
    """Ignore differences in case, spacing and punctuation style, but not in wording."""
    plain = unicodedata.normalize("NFKC", text).translate(_PLAIN).casefold()
    return re.sub(r"\s+", " ", plain).strip(" \"'")


def find_problems(draft: DraftAnswer, evidence: list[Evidence]) -> list[str]:
    """Reasons to reject a draft. An empty list means that every quote is real."""
    if not draft.claims:
        return ["There are no claims. Set answerable to false if the evidence is not enough."]
    texts = {item.evidence_id: _normalise(f"{item.title}\n{item.text}") for item in evidence}
    problems = []
    for number, claim in enumerate(draft.claims, start=1):
        for citation in claim.citations:
            text = texts.get(citation.evidence_id)
            quote = _normalise(citation.quote)
            if text is None:
                problems.append(
                    f"Claim {number} cites {citation.evidence_id[:20]}, which does not exist."
                )
            elif len(quote) < _MIN_QUOTE_LENGTH:
                problems.append(f"Claim {number} has a quote that is too short to prove anything.")
            elif quote not in text:
                problems.append(
                    f"Claim {number}: these words are not in {citation.evidence_id}:"
                    f' "{citation.quote[:200]}"'
                )
    return problems


def render_answer(draft: DraftAnswer) -> str:
    """Join the claims, putting each one's source numbers after it."""
    sentences = []
    for claim in draft.claims:
        sources = dict.fromkeys(citation.evidence_id for citation in claim.citations)
        sentences.append(f"{claim.text.strip()} {''.join(f'[{source}]' for source in sources)}")
    return "\n".join(sentences)


def cite(evidence: Evidence, quote: str) -> Citation:
    return Citation(**evidence.model_dump(exclude={"text"}), quote=quote)
