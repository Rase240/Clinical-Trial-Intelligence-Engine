import pytest
from conftest import FakeEmbedder, RawFactory

from ctie.ingest.transform import parse_study
from ctie.models import Section
from ctie.retrieval.chunking import chunk_study, split_eligibility, split_text


def test_split_eligibility_separates_who_can_and_cannot_join() -> None:
    parts = split_eligibility(
        "Adults only\n\nKey Inclusion Criteria:\n* HbA1c above 7%\n\n"
        "Exclusion Criteria:\n* Pregnant"
    )
    assert parts == {
        Section.ELIGIBILITY: "Adults only",
        Section.INCLUSION: "Key Inclusion Criteria:\n* HbA1c above 7%",
        Section.EXCLUSION: "Exclusion Criteria:\n* Pregnant",
    }


@pytest.mark.parametrize(
    "line",
    [
        "Non-inclusion criteria:",
        "EXCLUSION CRITERIA",
        "Exclusion Criteria: pregnant women",
        "Group 2 Exclusion Criteria",
        "* exclusion criteria (healthy volunteers)",
    ],
)
def test_exclusion_headings(line: str) -> None:
    assert split_eligibility(line) == {Section.EXCLUSION: line}


@pytest.mark.parametrize(
    "line",
    [
        "* Not meeting the inclusion criteria",
        "Other protocol-defined inclusion/exclusion criteria may apply",
        "* History of chronic total occlusion",
        "* No exclusion criteria apply",
    ],
)
def test_ordinary_lines_do_not_change_the_section(line: str) -> None:
    text = f"Exclusion Criteria:\n{line}\n* Last"
    assert split_eligibility(text) == {Section.EXCLUSION: text}


def test_split_text_respects_the_limit_and_keeps_every_word(embedder: FakeEmbedder) -> None:
    text = "one two three\nfour five\n" + "word " * 25 + "end. Next sentence here.\nlast"
    pieces = split_text(text, embedder.count_tokens, limit=10)
    assert max(embedder.count_tokens(pieces)) <= 10
    assert " ".join(pieces).split() == text.split()
    assert pieces[0] == "one two three\nfour five"


def test_chunk_study_ids_and_header(make_raw: RawFactory, embedder: FakeEmbedder) -> None:
    raw = make_raw(
        armsInterventionsModule={"interventions": [{"type": "DRUG", "name": "Metformin"}]}
    )
    chunks = chunk_study(parse_study(raw), embedder.count_tokens)
    assert [chunk.chunk_id for chunk in chunks] == [
        "NCT00000001:description:0",
        "NCT00000001:eligibility_inclusion:0",
        "NCT00000001:interventions_outcomes:0",
    ]
    assert chunks[1].text == "Inclusion Criteria:\n* HbA1c >= 7%"
    assert chunks[1].embedding_text().startswith("A trial of metformin\nInclusion criteria")
    assert chunks[2].text == "Drug: Metformin"
