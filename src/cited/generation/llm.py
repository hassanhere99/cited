from typing import Any, Protocol

import anthropic

from cited.config import Settings


class LLMOutputError(Exception):
    """The model did not return the forced tool call."""


class LLM(Protocol):
    def generate(self, system: str, user: str, tool: dict[str, Any]) -> dict[str, Any]:
        """Run one turn that must call `tool` and return the tool call's input."""
        ...


class AnthropicLLM:
    def __init__(self, settings: Settings) -> None:
        if settings.anthropic_api_key is None:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
        self._model = settings.llm_model
        self._max_tokens = settings.llm_max_tokens

    def generate(self, system: str, user: str, tool: dict[str, Any]) -> dict[str, Any]:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
        )
        for block in message.content:
            if block.type == "tool_use":
                return block.input
        raise LLMOutputError(f"no tool call in response (stop_reason={message.stop_reason})")
