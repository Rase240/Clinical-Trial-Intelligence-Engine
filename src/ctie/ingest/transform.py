"""Turn one raw API record into a validated Study."""

import html
import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from ctie.models import Intervention, Location, MeshTerm, Outcome, Study

type Raw = Mapping[str, Any]

# The API returns Markdown, so "age > 18" arrives as "age \> 18".
_MARKDOWN_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
_INLINE_SPACE = re.compile(r"[^\S\n]+")
_BLANK_LINES = re.compile(r"\n{3,}")

_AGE = re.compile(r"^(\d+) (Year|Month|Week|Day|Hour|Minute)s?$")
_UNITS_PER_YEAR = {
    "Year": 1.0,
    "Month": 12.0,
    "Week": 365.25 / 7,
    "Day": 365.25,
    "Hour": 365.25 * 24,
    "Minute": 365.25 * 24 * 60,
}


def _unescape_html(text: str) -> str:
    """Some records were escaped more than once ("&amp;lt;"), so repeat until nothing changes."""
    while (unescaped := html.unescape(text)) != text:
        text = unescaped
    return text


def clean_text(value: str | None) -> str:
    """Undo Markdown and HTML escaping and tidy spaces, keeping line breaks."""
    if not value:
        return ""
    text = _unescape_html(_MARKDOWN_ESCAPE.sub(r"\1", value)).replace("\r\n", "\n")
    lines = (_INLINE_SPACE.sub(" ", line).rstrip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def clean_line(value: str | None) -> str:
    """Clean a short field, such as a name, onto a single line."""
    return " ".join(clean_text(value).split())


def parse_age(value: str | None) -> float | None:
    """Convert "18 Years" or "6 Months" to years. A missing age stays None."""
    if value is None:
        return None
    match = _AGE.match(value.strip())
    if match is None:
        raise ValueError(f"unrecognised age: {value!r}")
    return round(int(match[1]) / _UNITS_PER_YEAR[match[2]], 4)


def parse_date(value: str | None) -> date | None:
    """Parse "2026-01-12" or "2026-01". A month-only date becomes the first of the month."""
    if value is None:
        return None
    return date.fromisoformat(f"{value}-01" if len(value) == 7 else value)


def _unique_lines(values: Iterable[str]) -> tuple[str, ...]:
    """Clean each value, dropping blanks and repeats that differ only by case."""
    unique: dict[str, str] = {}
    for value in values:
        line = clean_line(value)
        if line:
            unique.setdefault(line.casefold(), line)
    return tuple(unique.values())


def _mesh(module: Raw, key: str) -> tuple[MeshTerm, ...]:
    terms = {
        term["id"]: MeshTerm(id=term["id"], label=term["term"]) for term in module.get(key, [])
    }
    return tuple(terms[term_id] for term_id in sorted(terms))


def _outcomes(module: Raw, key: str) -> tuple[Outcome, ...]:
    return tuple(
        Outcome(
            measure=clean_line(item.get("measure")),
            description=clean_text(item.get("description")),
            time_frame=clean_line(item.get("timeFrame")),
        )
        for item in module.get(key, [])
    )


def parse_study(raw: Raw) -> Study:
    """Build a Study. Raises KeyError or ValueError if the record is unusable."""
    protocol: Raw = raw["protocolSection"]
    derived: Raw = raw.get("derivedSection", {})

    identification = protocol["identificationModule"]
    status = protocol["statusModule"]
    design = protocol.get("designModule", {})
    description = protocol.get("descriptionModule", {})
    eligibility = protocol.get("eligibilityModule", {})
    outcomes = protocol.get("outcomesModule", {})
    condition_mesh = derived.get("conditionBrowseModule", {})
    intervention_mesh = derived.get("interventionBrowseModule", {})

    if design.get("studyType") != "INTERVENTIONAL":
        raise ValueError(f"not an interventional study: {design.get('studyType')!r}")

    return Study(
        nct_id=identification["nctId"],
        title=clean_line(identification["briefTitle"]),
        official_title=clean_line(identification.get("officialTitle")),
        status=status["overallStatus"],
        phases=tuple(design.get("phases", [])),
        conditions=_unique_lines(protocol.get("conditionsModule", {}).get("conditions", [])),
        condition_concepts=_mesh(condition_mesh, "meshes"),
        condition_ancestors=_mesh(condition_mesh, "ancestors"),
        interventions=tuple(
            Intervention(
                type=item["type"],
                name=clean_line(item["name"]),
                description=clean_text(item.get("description")),
                other_names=_unique_lines(item.get("otherNames", [])),
            )
            for item in protocol.get("armsInterventionsModule", {}).get("interventions", [])
        ),
        intervention_concepts=_mesh(intervention_mesh, "meshes"),
        intervention_ancestors=_mesh(intervention_mesh, "ancestors"),
        brief_summary=clean_text(description.get("briefSummary")),
        detailed_description=clean_text(description.get("detailedDescription")),
        eligibility_criteria=clean_text(eligibility.get("eligibilityCriteria")),
        primary_outcomes=_outcomes(outcomes, "primaryOutcomes"),
        secondary_outcomes=_outcomes(outcomes, "secondaryOutcomes"),
        sex=eligibility.get("sex"),
        min_age_years=parse_age(eligibility.get("minimumAge")),
        max_age_years=parse_age(eligibility.get("maximumAge")),
        healthy_volunteers=eligibility.get("healthyVolunteers"),
        enrollment=design.get("enrollmentInfo", {}).get("count"),
        lead_sponsor=clean_line(
            protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name")
        ),
        locations=tuple(
            Location(
                facility=clean_line(site.get("facility")),
                city=clean_line(site.get("city")),
                state=clean_line(site.get("state")),
                country=clean_line(site.get("country")),
                status=site.get("status", ""),
            )
            for site in protocol.get("contactsLocationsModule", {}).get("locations", [])
        ),
        start_date=parse_date(status.get("startDateStruct", {}).get("date")),
        completion_date=parse_date(status.get("completionDateStruct", {}).get("date")),
        first_posted_date=parse_date(status["studyFirstPostDateStruct"]["date"]),
        last_update_date=parse_date(status["lastUpdatePostDateStruct"]["date"]),
    )
