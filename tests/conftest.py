from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ctie.config import Settings

type RawFactory = Callable[..., dict[str, Any]]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, request_interval_seconds=0)


@pytest.fixture(scope="session")
def make_raw() -> RawFactory:
    """Build a small record in the API's shape."""

    def build(nct_id: str = "NCT00000001", **protocol: Any) -> dict[str, Any]:
        return {
            "protocolSection": {
                "identificationModule": {"nctId": nct_id, "briefTitle": "A trial of metformin"},
                "statusModule": {
                    "overallStatus": "RECRUITING",
                    "startDateStruct": {"date": "2024-03"},
                    "studyFirstPostDateStruct": {"date": "2024-01-15"},
                    "lastUpdatePostDateStruct": {"date": "2025-06-30"},
                },
                "designModule": {
                    "studyType": "INTERVENTIONAL",
                    "phases": ["PHASE2", "PHASE3"],
                    "enrollmentInfo": {"count": 120},
                },
                "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
                "eligibilityModule": {
                    "eligibilityCriteria": "Inclusion Criteria:\n\n* HbA1c \\>= 7%",
                    "minimumAge": "18 Years",
                    "sex": "ALL",
                },
                **protocol,
            },
            "derivedSection": {
                "conditionBrowseModule": {
                    "meshes": [{"id": "D003924", "term": "Diabetes Mellitus, Type 2"}],
                    "ancestors": [{"id": "D003920", "term": "Diabetes Mellitus"}],
                }
            },
        }

    return build
