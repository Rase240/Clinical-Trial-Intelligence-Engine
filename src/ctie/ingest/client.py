"""A polite client for the ClinicalTrials.gov REST API (v2)."""

import time
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, Self

import httpx
import structlog
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from ctie.config import Settings

log = structlog.get_logger(__name__)

MAX_PAGE_SIZE = 1000
MAX_RETRY_AFTER_SECONDS = 120.0

_backoff = wait_exponential_jitter(initial=1, max=30)


class IncompleteDownloadError(RuntimeError):
    """The API returned a different number of records than it promised."""


def _is_temporary(error: BaseException) -> bool:
    """Retry network trouble, rate limits and server errors. Never retry our own mistakes."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)


def _wait_seconds(state: RetryCallState) -> float:
    """Wait as long as the server asks, or back off exponentially if it does not say."""
    error = state.outcome.exception() if state.outcome else None
    if isinstance(error, httpx.HTTPStatusError):
        retry_after = error.response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return min(float(retry_after), MAX_RETRY_AFTER_SECONDS)
    return _backoff(state)


def _log_retry(state: RetryCallState) -> None:
    log.warning(
        "request_retry",
        attempt=state.attempt_number,
        error=repr(state.outcome.exception()) if state.outcome else None,
        wait_seconds=round(state.next_action.sleep, 1) if state.next_action else None,
    )


class ClinicalTrialsClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx.Client(
            base_url=settings.api_base_url,
            timeout=settings.request_timeout_seconds,
            transport=transport,
        )
        self._interval = settings.request_interval_seconds
        self._max_attempts = settings.request_max_attempts
        self._sleep = sleep
        self._next_request_at = 0.0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._http.close()

    def data_timestamp(self) -> str:
        """When the registry's data was last refreshed, such as "2026-12-18T10:00:05"."""
        return str(self._get("/version", {})["dataTimestamp"])

    def fetch_studies(self, query: Mapping[str, str], limit: int) -> list[dict[str, Any]]:
        """Follow the page tokens until `limit` studies, or every match, has arrived."""
        studies: list[dict[str, Any]] = []
        params: dict[str, str | int] = {
            **query,
            "countTotal": "true",
            "pageSize": min(limit, MAX_PAGE_SIZE),
        }
        page = self._get("/studies", params)
        expected = min(limit, int(page["totalCount"]))
        studies.extend(page["studies"])

        while len(studies) < expected and (token := page.get("nextPageToken")):
            page = self._get("/studies", {**params, "pageToken": token})
            studies.extend(page["studies"])

        studies = studies[:limit]
        if len(studies) != expected:
            raise IncompleteDownloadError(f"expected {expected} studies, received {len(studies)}")
        return studies

    def _get(self, path: str, params: Mapping[str, str | int]) -> dict[str, Any]:
        retrying = Retrying(
            retry=retry_if_exception(_is_temporary),
            stop=stop_after_attempt(self._max_attempts),
            wait=_wait_seconds,
            before_sleep=_log_retry,
            sleep=self._sleep,
            reraise=True,
        )
        return retrying(self._get_once, path, params)

    def _get_once(self, path: str, params: Mapping[str, str | int]) -> dict[str, Any]:
        self._throttle()
        response = self._http.get(path, params=dict(params))
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data

    def _throttle(self) -> None:
        delay = self._next_request_at - time.monotonic()
        if delay > 0:
            self._sleep(delay)
        self._next_request_at = time.monotonic() + self._interval
