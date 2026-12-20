"""Split a study into short passages that each make sense on their own."""

import re
from collections.abc import Callable, Iterable, Sequence

from ctie.models import Chunk, Outcome, Section, Study

# Counts tokens for many texts at once, because one call per line would be slow.
type TokenCounter = Callable[[Sequence[str]], list[int]]

# The embedding model ignores everything after 512 tokens. 400 leaves room for the header.
MAX_BODY_TOKENS = 400

_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+")

# A heading such as "Key Inclusion Criteria:" or "Exclusion Criteria for patients".
_HEADING = re.compile(
    r"^\W*(?:\d+\W+)?(?:[\w/-]+\s+){0,4}?(?P<kind>non[- ]inclusion|inclusion|exclusion)s?\b"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)
_NOT_A_HEADING = re.compile(
    r"\b(not|no|any|meets?|meeting|apply|applied|applies|protocol|according|none)\b", re.IGNORECASE
)


def _heading_section(line: str) -> Section | None:
    match = _HEADING.match(line)
    if match is None:
        return None
    heading = line.split(":", 1)[0]
    both = re.search(r"inclusion", heading, re.I) and re.search(r"exclusion", heading, re.I)
    if both or len(heading) > 80 or _NOT_A_HEADING.search(heading):
        return None
    # Without a colon, only accept lines that are clearly a title.
    is_title = re.match(r"^\W*((in|ex)clusion|.*clusion criteria\b)\W*", heading, re.I)
    if ":" not in line and not is_title:
        return None
    return Section.INCLUSION if match["kind"].lower() == "inclusion" else Section.EXCLUSION


def split_eligibility(text: str) -> dict[Section, str]:
    """Separate who can join from who cannot, so one is never mistaken for the other."""
    lines: dict[Section, list[str]] = {}
    current = Section.ELIGIBILITY
    for line in text.split("\n"):
        current = _heading_section(line) or current
        lines.setdefault(current, []).append(line)
    parts = {section: "\n".join(content).strip() for section, content in lines.items()}
    return {section: content for section, content in parts.items() if content}


def _pack(pieces: Iterable[tuple[str, int]], joiner: str, limit: int) -> list[str]:
    """Join neighbouring (text, token count) pieces until the next one would not fit."""
    packed: list[str] = []
    current: list[str] = []
    used = 0
    for piece, size in pieces:
        if current and used + size > limit:
            packed.append(joiner.join(current))
            current, used = [], 0
        current.append(piece)
        used += size
    if current:
        packed.append(joiner.join(current))
    return packed


def _with_sizes(texts: list[str], count_tokens: TokenCounter) -> list[tuple[str, int]]:
    return list(zip(texts, count_tokens(texts), strict=True))


def _split_long_line(line: str, count_tokens: TokenCounter, limit: int) -> list[str]:
    """Break a line that is too long at sentence ends or, failing that, between words."""
    pieces: list[tuple[str, int]] = []
    for sentence, size in _with_sizes(_SENTENCE_END.split(line), count_tokens):
        if size <= limit:
            pieces.append((sentence, size))
        else:
            pieces += _with_sizes(sentence.split(" "), count_tokens)
    return _pack(pieces, " ", limit)


def split_text(text: str, count_tokens: TokenCounter, limit: int = MAX_BODY_TOKENS) -> list[str]:
    """Pack whole lines (paragraphs or bullets) into passages of at most `limit` tokens."""
    pieces: list[tuple[str, int]] = []
    lines = [line for line in text.split("\n") if line.strip()]
    for line, size in _with_sizes(lines, count_tokens):
        if size <= limit:
            pieces.append((line, size))
        else:
            pieces += _with_sizes(_split_long_line(line, count_tokens, limit), count_tokens)
    return _pack(pieces, "\n", limit)


def _outcome_lines(kind: str, outcomes: Iterable[Outcome]) -> list[str]:
    lines = []
    for outcome in outcomes:
        line = f"{kind} outcome: {outcome.measure}"
        if outcome.time_frame:
            line += f" (time frame: {outcome.time_frame})"
        if outcome.description:
            line += f". {' '.join(outcome.description.split())}"
        lines.append(line)
    return lines


def _section_texts(study: Study) -> dict[Section, str]:
    description = [f"Conditions: {'; '.join(study.conditions)}"]
    description += [text for text in (study.brief_summary, study.detailed_description) if text]

    interventions = []
    for item in study.interventions:
        line = f"{item.type.replace('_', ' ').capitalize()}: {item.name}"
        if item.other_names:
            line += f" (also called {'; '.join(item.other_names)})"
        if item.description:
            line += f". {' '.join(item.description.split())}"
        interventions.append(line)
    interventions += _outcome_lines("Primary", study.primary_outcomes)
    interventions += _outcome_lines("Secondary", study.secondary_outcomes)

    texts = {Section.DESCRIPTION: "\n".join(description)}
    texts |= split_eligibility(study.eligibility_criteria)
    texts[Section.INTERVENTIONS] = "\n".join(interventions)
    return texts


def chunk_study(study: Study, count_tokens: TokenCounter) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{study.nct_id}:{section}:{ordinal}",
            nct_id=study.nct_id,
            section=section,
            ordinal=ordinal,
            title=study.title,
            text=text,
        )
        for section, section_text in _section_texts(study).items()
        for ordinal, text in enumerate(split_text(section_text, count_tokens))
    ]
