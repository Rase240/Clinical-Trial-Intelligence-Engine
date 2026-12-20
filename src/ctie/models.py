"""The cleaned-up study record, and the text chunks made from it."""

import hashlib
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Phase(StrEnum):
    NA = "NA"
    EARLY_PHASE1 = "EARLY_PHASE1"
    PHASE1 = "PHASE1"
    PHASE2 = "PHASE2"
    PHASE3 = "PHASE3"
    PHASE4 = "PHASE4"


class RecruitmentStatus(StrEnum):
    """Statuses an interventional study can have."""

    NOT_YET_RECRUITING = "NOT_YET_RECRUITING"
    RECRUITING = "RECRUITING"
    ENROLLING_BY_INVITATION = "ENROLLING_BY_INVITATION"
    ACTIVE_NOT_RECRUITING = "ACTIVE_NOT_RECRUITING"
    COMPLETED = "COMPLETED"
    SUSPENDED = "SUSPENDED"
    TERMINATED = "TERMINATED"
    WITHDRAWN = "WITHDRAWN"
    UNKNOWN = "UNKNOWN"


class InterventionType(StrEnum):
    BEHAVIORAL = "BEHAVIORAL"
    BIOLOGICAL = "BIOLOGICAL"
    COMBINATION_PRODUCT = "COMBINATION_PRODUCT"
    DEVICE = "DEVICE"
    DIAGNOSTIC_TEST = "DIAGNOSTIC_TEST"
    DIETARY_SUPPLEMENT = "DIETARY_SUPPLEMENT"
    DRUG = "DRUG"
    GENETIC = "GENETIC"
    PROCEDURE = "PROCEDURE"
    RADIATION = "RADIATION"
    OTHER = "OTHER"


class Sex(StrEnum):
    ALL = "ALL"
    FEMALE = "FEMALE"
    MALE = "MALE"


class Record(BaseModel):
    """Base for stored records: read-only, and strict about unexpected fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class MeshTerm(Record):
    id: str = Field(pattern=r"^[A-Z]\d+$")
    label: str = Field(min_length=1)


class Intervention(Record):
    type: InterventionType
    name: str = Field(min_length=1)
    description: str = ""
    other_names: tuple[str, ...] = ()


class Outcome(Record):
    measure: str = Field(min_length=1)
    description: str = ""
    time_frame: str = ""


class Location(Record):
    facility: str = ""
    city: str = ""
    state: str = ""
    country: str = ""
    status: str = ""


class Study(Record):
    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    title: str = Field(min_length=1)
    official_title: str = ""
    status: RecruitmentStatus
    phases: tuple[Phase, ...] = ()

    conditions: tuple[str, ...] = Field(min_length=1)
    condition_concepts: tuple[MeshTerm, ...] = ()
    condition_ancestors: tuple[MeshTerm, ...] = ()
    interventions: tuple[Intervention, ...] = ()
    intervention_concepts: tuple[MeshTerm, ...] = ()
    intervention_ancestors: tuple[MeshTerm, ...] = ()

    brief_summary: str = ""
    detailed_description: str = ""
    eligibility_criteria: str = ""
    primary_outcomes: tuple[Outcome, ...] = ()
    secondary_outcomes: tuple[Outcome, ...] = ()

    # None means "the source does not say". It never means zero or "no limit".
    sex: Sex | None = None
    min_age_years: float | None = Field(default=None, ge=0)
    max_age_years: float | None = Field(default=None, ge=0)
    healthy_volunteers: bool | None = None
    enrollment: int | None = Field(default=None, ge=0)

    lead_sponsor: str = ""
    locations: tuple[Location, ...] = ()

    start_date: date | None = None
    completion_date: date | None = None
    first_posted_date: date
    last_update_date: date

    @property
    def url(self) -> str:
        return f"https://clinicaltrials.gov/study/{self.nct_id}"

    def source_hash(self) -> str:
        """Fingerprint of the content. It changes if, and only if, the record changes."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class Section(StrEnum):
    DESCRIPTION = "description"
    ELIGIBILITY = "eligibility"  # text that is not under an inclusion or exclusion heading
    INCLUSION = "eligibility_inclusion"
    EXCLUSION = "eligibility_exclusion"
    INTERVENTIONS = "interventions_outcomes"

    @property
    def label(self) -> str:
        return _SECTION_LABELS[self]


_SECTION_LABELS = {
    Section.DESCRIPTION: "Description",
    Section.ELIGIBILITY: "Eligibility criteria",
    Section.INCLUSION: "Inclusion criteria (who can join)",
    Section.EXCLUSION: "Exclusion criteria (who cannot join)",
    Section.INTERVENTIONS: "Interventions and outcomes",
}


class Chunk(Record):
    chunk_id: str
    nct_id: str
    section: Section
    ordinal: int = Field(ge=0)
    title: str
    text: str = Field(min_length=1)

    def embedding_text(self) -> str:
        """The header tells the model what a lone bullet like "HbA1c above 10%" belongs to."""
        return f"{self.title[:250]}\n{self.section.label}\n{self.text}"

    def text_hash(self) -> str:
        return hashlib.sha256(self.embedding_text().encode()).hexdigest()
