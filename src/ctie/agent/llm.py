"""The only file that talks to Gemini."""

from typing import Protocol

import structlog
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from ctie.agent.schemas import Usage
from ctie.config import Settings

log = structlog.get_logger(__name__)


class ModelUnavailableError(RuntimeError):
    """The call failed even after retries: a timeout, a rate limit, a bad key, and so on."""


class InvalidOutputError(RuntimeError):
    """The model replied, but not in the shape we asked for."""

    def __init__(self, message: str, usage: Usage) -> None:
        super().__init__(message)
        self.usage = usage


class LanguageModel(Protocol):
    """What the agent needs from a model. Tests pass in a scripted one."""

    async def generate[T: BaseModel](
        self, schema: type[T], system: str, user: str
    ) -> tuple[T, Usage]: ...


class GeminiModel:
    def __init__(self, settings: Settings, base_url: str | None = None) -> None:
        if settings.google_api_key is None:
            raise ModelUnavailableError("GOOGLE_API_KEY is not set")
        # The client retries rate limits and server errors itself, waiting longer each time.
        self._model = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            api_key=settings.google_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_attempts,
            base_url=base_url,
        )

    async def generate[T: BaseModel](
        self, schema: type[T], system: str, user: str
    ) -> tuple[T, Usage]:
        """Ask for a reply in the shape of `schema`, and check that we got one."""
        structured = self._model.with_structured_output(
            schema, method="json_schema", include_raw=True
        )
        try:
            reply = await structured.ainvoke([SystemMessage(system), HumanMessage(user)])
        except Exception as error:
            # Google, LangChain and the network layer each have their own error types.
            log.warning("llm_call_failed", error=type(error).__name__, schema=schema.__name__)
            raise ModelUnavailableError(f"Gemini call failed: {type(error).__name__}") from error

        assert isinstance(reply, dict)  # guaranteed by include_raw=True
        usage = _usage(reply["raw"])
        parsed = reply["parsed"]
        if not isinstance(parsed, schema):
            raise InvalidOutputError(str(reply["parsing_error"] or "empty reply")[:1_000], usage)
        return parsed, usage


def _usage(message: AIMessage) -> Usage:
    counts = message.usage_metadata
    if counts is None:
        return Usage(llm_calls=1)
    return Usage(
        llm_calls=1, input_tokens=counts["input_tokens"], output_tokens=counts["output_tokens"]
    )
