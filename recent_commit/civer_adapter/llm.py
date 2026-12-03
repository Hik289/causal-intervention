from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable, Mapping, Optional

from .aio import call, is_async_callable

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(reply: Any) -> Any:
    if isinstance(reply, (dict, list)):
        return reply
    if not isinstance(reply, str):
        return None
    candidates = [reply.strip(), *(match.group(1).strip() for match in FENCE.finditer(reply))]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    decoder = json.JSONDecoder()
    for index, char in enumerate(reply):
        if char in "{[":
            try:
                return decoder.raw_decode(reply, index)[0]
            except ValueError:
                continue
    return None


def _wants_two_arguments(function: Callable[..., Any]) -> bool:
    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        return True
    if any(item.kind == item.VAR_POSITIONAL for item in parameters):
        return True
    required = [
        item
        for item in parameters
        if item.kind in (item.POSITIONAL_ONLY, item.POSITIONAL_OR_KEYWORD) and item.default is item.empty
    ]
    return len(required) >= 2


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return str(value.get("text") or value.get("content") or "")
    return str(getattr(value, "text", None) or getattr(value, "content", None) or "")


class FunctionModel:
    def __init__(self, function: Callable[..., Any]) -> None:
        self._function = function
        self._two = _wants_two_arguments(function)

    async def complete(self, system: str, user: str) -> str:
        if self._two:
            reply = await call(self._function, system, user)
        else:
            reply = await call(self._function, f"{system}\n\n{user}")
        return _text(reply)


class OpenAIChat:
    def __init__(self, model: str, client: Any = None, **options: Any) -> None:
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI()
        self._client = client
        self._model = model
        self._options = options

    async def complete(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response = await call(self._client.chat.completions.create, model=self._model, messages=messages, **self._options)
        choice = response["choices"][0] if isinstance(response, Mapping) else response.choices[0]
        message = choice["message"] if isinstance(choice, Mapping) else choice.message
        content = message["content"] if isinstance(message, Mapping) else message.content
        return content or ""


class AnthropicChat:
    def __init__(self, model: str, client: Any = None, *, max_tokens: int = 4096, **options: Any) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic()
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._options = options

    async def complete(self, system: str, user: str) -> str:
        response = await call(
            self._client.messages.create,
            model=self._model,
            system=system,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": user}],
            **self._options,
        )
        blocks = response["content"] if isinstance(response, Mapping) else response.content
        parts = []
        for block in blocks:
            kind = block.get("type") if isinstance(block, Mapping) else getattr(block, "type", None)
            if kind == "text":
                parts.append(_text(block))
        return "".join(parts)


def as_chat_model(value: Any) -> Optional[Any]:
    if value is None:
        return None
    if isinstance(value, str):
        provider, _, model = value.partition(":")
        if not model:
            raise ValueError("an LLM spec reads 'openai:<model>' or 'anthropic:<model>'")
        if provider == "openai":
            return OpenAIChat(model)
        if provider == "anthropic":
            return AnthropicChat(model)
        raise ValueError(f"unknown LLM provider {provider!r}: use openai or anthropic, or pass a function")
    complete = getattr(value, "complete", None)
    if complete is not None and is_async_callable(complete):
        return value
    if complete is not None and callable(complete):
        return FunctionModel(complete)
    if callable(value):
        return FunctionModel(value)
    raise TypeError("an LLM is a function of (system, user) or (prompt), or an object with complete(system, user)")
