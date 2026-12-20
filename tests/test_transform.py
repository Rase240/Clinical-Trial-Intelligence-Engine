from datetime import date

import pytest
from conftest import RawFactory
from pydantic import ValidationError

from ctie.ingest.transform import clean_line, clean_text, parse_age, parse_date, parse_study
from ctie.models import Phase


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"T1D duration \>1 year", "T1D duration >1 year"),
        (r"range \[5, 10\] \& up", "range [5, 10] & up"),
        ("BP &gt; 140", "BP > 140"),
        ("BP &amp;amp;lt;95 mmHg", "BP <95 mmHg"),  # escaped three times
        (r"2014\_09", "2014_09"),
        (r"and\or", r"and\or"),  # a real backslash is kept
        ("a  b\t c \n\n\n\n* d", "a b c\n\n* d"),
        (None, ""),
    ],
)
def test_clean_text(raw: str | None, expected: str) -> None:
    assert clean_text(raw) == expected


def test_clean_line_joins_lines() -> None:
    assert clean_line(" Drug\n A ") == "Drug A"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("18 Years", 18.0), ("1 Year", 1.0), ("6 Months", 0.5), ("2 Weeks", 0.0383), (None, None)],
)
def test_parse_age(raw: str | None, expected: float | None) -> None:
    assert parse_age(raw) == expected


def test_parse_age_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="unrecognised age"):
        parse_age("eighteen")


def test_parse_date_handles_month_only() -> None:
    assert parse_date("2026-07") == date(2026, 7, 1)
    assert parse_date("2026-07-19") == date(2026, 7, 19)
    assert parse_date(None) is None


def test_parse_study(make_raw: RawFactory) -> None:
    study = parse_study(make_raw())

    assert study.phases == (Phase.PHASE2, Phase.PHASE3)
    assert study.eligibility_criteria == "Inclusion Criteria:\n\n* HbA1c >= 7%"
    assert [term.id for term in study.condition_ancestors] == ["D003920"]
    assert study.start_date == date(2024, 3, 1)
    assert study.url == "https://clinicaltrials.gov/study/NCT00000001"


def test_missing_values_stay_unknown(make_raw: RawFactory) -> None:
    study = parse_study(make_raw(eligibilityModule={}))

    assert study.min_age_years is None
    assert study.max_age_years is None
    assert study.sex is None


def test_repeated_conditions_are_merged(make_raw: RawFactory) -> None:
    raw = make_raw(conditionsModule={"conditions": ["Asthma", "asthma ", "COPD"]})
    assert parse_study(raw).conditions == ("Asthma", "COPD")


@pytest.mark.parametrize(
    "broken",
    [
        {"conditionsModule": {}},
        {"designModule": {"studyType": "OBSERVATIONAL"}},
        {"designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE9"]}},
    ],
)
def test_unusable_records_are_rejected(
    make_raw: RawFactory, broken: dict[str, dict[str, object]]
) -> None:
    with pytest.raises((ValueError, ValidationError)):
        parse_study(make_raw(**broken))


def test_hash_changes_only_with_content(make_raw: RawFactory) -> None:
    original = parse_study(make_raw()).source_hash()
    edited = parse_study(make_raw(descriptionModule={"briefSummary": "New"})).source_hash()

    assert parse_study(make_raw()).source_hash() == original
    assert edited != original
