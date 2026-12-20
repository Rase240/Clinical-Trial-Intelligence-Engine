from collections.abc import Iterator
from typing import Any

import pytest
from conftest import ScriptedModel
from fastapi.testclient import TestClient

from ctie.agent.graph import TrialAgent
from ctie.api.app import Services, create_app
from ctie.config import Settings
from ctie.retrieval.search import TrialSearch

LIST_PLAN = {"route": "structured", "filters": {"phases": ["PHASE2"]}}


def make_client(settings: Settings, services: Services | None) -> TestClient:
    return TestClient(create_app(settings, services), raise_server_exceptions=False)


@pytest.fixture
def client(settings: Settings, search: TrialSearch) -> Iterator[TestClient]:
    agent = TrialAgent(search, ScriptedModel(LIST_PLAN))
    with make_client(settings, Services(search=search, agent=agent)) as client:
        yield client


def test_search_by_filters(client: TestClient) -> None:
    body = client.post("/v1/search", json={"filters": {"conditions": ["asthma"]}}).json()
    assert body["total_matches"] == 2
    assert [trial["nct_id"] for trial in body["trials"]] == ["NCT00000005", "NCT00000003"]
    assert body["matched_terms"][0]["concept_label"] == "Asthma"
    assert body["snapshot_date"] == "2026-01-01"


def test_search_by_meaning_within_filters(client: TestClient) -> None:
    request = {"query": "salbutamol", "filters": {"statuses": ["RECRUITING"]}, "limit": 1}
    body = client.post("/v1/search", json=request).json()
    assert [trial["nct_id"] for trial in body["trials"]] == ["NCT00000003"]
    assert "Salbutamol" in body["trials"][0]["passages"][0]["text"]


def test_ask(client: TestClient) -> None:
    response = client.post("/v1/ask", json={"question": "Which trials are phase 2?"})
    body = response.json()
    assert body["answer"].startswith("1 trial matches.")
    assert body["citations"][0]["url"] == "https://clinicaltrials.gov/study/NCT00000002"
    assert body["usage"]["estimated_cost_usd"] > 0
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "retrieved" not in body


def test_get_trial(client: TestClient) -> None:
    body = client.get("/v1/trials/nct00000003").json()
    assert body["trial"]["conditions"][0] == "Asthma"


@pytest.mark.parametrize(
    ("method", "path", "json", "status", "code"),
    [
        ("GET", "/v1/trials/NCT99999999", None, 404, "not_found"),
        ("GET", "/v1/trials/hello", None, 422, "invalid_request"),
        ("GET", "/nowhere", None, 404, "not_found"),
        ("POST", "/v1/search", {}, 422, "invalid_request"),
        ("POST", "/v1/search", {"filters": {"phases": ["PHASE9"]}}, 422, "invalid_request"),
        ("POST", "/v1/search", {"query": "x" * 501}, 422, "invalid_request"),
        ("POST", "/v1/ask", {"question": ""}, 422, "invalid_request"),
        ("POST", "/v1/ask", {}, 422, "invalid_request"),
    ],
)
def test_errors_share_one_shape(
    client: TestClient, method: str, path: str, json: Any, status: int, code: str
) -> None:
    response = client.request(method, path, json=json)
    assert response.status_code == status
    assert response.json().keys() == {"code", "message", "request_id"}
    assert response.json()["code"] == code


def test_health(client: TestClient) -> None:
    assert client.get("/health/live").json()["status"] == "ok"
    ready = client.get("/health/ready").json()
    assert (ready["questions_enabled"], ready["snapshot_date"]) == (True, "2026-01-01")


def test_without_data_the_service_starts_but_is_not_ready(settings: Settings) -> None:
    with make_client(settings, None) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert "ctie ingest" in ready.json()["message"]
        assert client.post("/v1/ask", json={"question": "Anything?"}).status_code == 503


def test_without_a_key_search_still_works(settings: Settings, search: TrialSearch) -> None:
    with make_client(settings, Services(search=search)) as client:
        assert client.get("/health/ready").json()["questions_enabled"] is False
        assert client.post("/v1/search", json={"query": "asthma"}).status_code == 200
        response = client.post("/v1/ask", json={"question": "Anything?"})
        assert response.status_code == 503
        assert "GOOGLE_API_KEY" in response.json()["message"]


def test_crashes_do_not_leak_details(
    client: TestClient, search: TrialSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(nct_ids: list[str]) -> None:
        raise RuntimeError("secret path C:/data")

    monkeypatch.setattr(search, "get_trials", crash)
    response = client.get("/v1/trials/NCT00000001")
    assert response.status_code == 500
    assert "secret" not in response.text
    assert response.json()["request_id"]
