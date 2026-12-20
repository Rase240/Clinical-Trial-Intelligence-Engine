from collections.abc import Callable
from typing import Any

import httpx
import pytest

from ctie.config import Settings
from ctie.ingest.client import ClinicalTrialsClient, IncompleteDownloadError

type Handler = Callable[[httpx.Request], httpx.Response]


def make_client(settings: Settings, handler: Handler) -> tuple[ClinicalTrialsClient, list[float]]:
    """A client whose network is faked and whose waits are recorded, not slept."""
    waits: list[float] = []
    client = ClinicalTrialsClient(settings, httpx.MockTransport(handler), sleep=waits.append)
    return client, waits


def page(ids: range, total: int, token: str | None = None) -> httpx.Response:
    body: dict[str, Any] = {"totalCount": total, "studies": [{"id": i} for i in ids]}
    if token:
        body["nextPageToken"] = token
    return httpx.Response(200, json=body)


def test_follows_pages_and_stops_at_limit(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "pageToken" not in request.url.params:
            return page(range(0, 3), total=100, token="next")
        assert request.url.params["pageToken"] == "next"
        return page(range(3, 6), total=100, token="more")

    client, _ = make_client(settings, handler)
    assert [study["id"] for study in client.fetch_studies({}, limit=5)] == [0, 1, 2, 3, 4]


def test_returns_everything_when_there_are_fewer_than_the_limit(settings: Settings) -> None:
    client, _ = make_client(settings, lambda _: page(range(2), total=2))
    assert len(client.fetch_studies({}, limit=50)) == 2


def test_detects_missing_records(settings: Settings) -> None:
    client, _ = make_client(settings, lambda _: page(range(2), total=10))
    with pytest.raises(IncompleteDownloadError, match="expected 10 studies, received 2"):
        client.fetch_studies({}, limit=50)


def test_retries_temporary_errors_and_obeys_retry_after(settings: Settings) -> None:
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(503),
            httpx.Response(200, json={"dataTimestamp": "2026-12-18T10:00:05"}),
        ]
    )
    client, waits = make_client(settings, lambda _: next(responses))

    assert client.data_timestamp() == "2026-12-18T10:00:05"
    assert waits[0] == 7
    assert len(waits) == 2


def test_retries_network_failures_then_gives_up(settings: Settings) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("offline", request=request)

    client, _ = make_client(settings, handler)
    with pytest.raises(httpx.ConnectError):
        client.data_timestamp()
    assert calls == settings.request_max_attempts


def test_does_not_retry_our_own_mistakes(settings: Settings) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400)

    client, _ = make_client(settings, handler)
    with pytest.raises(httpx.HTTPStatusError):
        client.data_timestamp()
    assert calls == 1


def test_spaces_out_requests(settings: Settings) -> None:
    slow = settings.model_copy(update={"request_interval_seconds": 5.0})
    client, waits = make_client(slow, lambda _: httpx.Response(200, json={"dataTimestamp": "x"}))

    client.data_timestamp()
    assert waits == []
    client.data_timestamp()
    assert waits[0] == pytest.approx(5.0, abs=0.5)
