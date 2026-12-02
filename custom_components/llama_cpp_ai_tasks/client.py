"""Small OpenAI Chat Completions client using Home Assistant's HTTP session."""

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from .const import DEFAULT_TIMEOUT


class APIError(Exception):
    """Server communication or completion validation failed."""


class AuthenticationError(APIError):
    """The server rejected the configured API key."""


@dataclass(frozen=True)
class Model:
    """An advertised text-generating model."""

    id: str
    supports_images: bool = False


def normalize_url(value: str) -> str:
    """Normalize a server URL without accepting embedded secrets or query strings."""
    parts = urlsplit(value.strip())
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Use an HTTP(S) base URL without credentials, query or fragment")
    _ = parts.port
    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


class Client:
    """Issue bounded requests without retries or server-side configuration changes."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str, api_key: str = ""):
        self.session = session
        self.base_url = normalize_url(base_url)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: int = DEFAULT_TIMEOUT,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            async with self.session.request(
                method,
                self.base_url + path,
                headers=self._headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout),
                allow_redirects=False,
            ) as response:
                if response.status in {401, 403}:
                    raise AuthenticationError("The server rejected the API key")
                if response.status < 200 or response.status >= 300:
                    raise APIError(f"The server returned HTTP {response.status}")
                data = await response.json()
                if not isinstance(data, dict):
                    raise APIError("The server returned an unexpected JSON response")
                return data
        except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError) as err:
            # Server bodies and network exception strings can contain private request data.
            raise APIError(
                "Cannot read a valid response from the server within the timeout"
            ) from err

    async def models(self, timeout: int = DEFAULT_TIMEOUT) -> list[Model]:
        """Discover chat models, excluding native decision-only and audio-only models."""
        data = await self._request("GET", "/models", timeout=timeout)
        items = data.get("data")
        if not isinstance(items, list):
            raise APIError("The model list is missing the data array")
        found = {}
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            architecture = item.get("architecture") or {}
            if not isinstance(architecture, dict):
                raise APIError("The model architecture metadata is invalid")
            if "text" not in architecture.get("output_modalities", ["text"]):
                continue
            vision = "image" in (architecture.get("input_modalities") or [])
            vision = vision or "multimodal" in (item.get("capabilities") or [])
            found[item["id"]] = Model(item["id"], vision)
        if not found:
            raise APIError("No text-generating models are exposed by this server")
        return list(found.values())

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
        timeout: int,
        schema: dict[str, Any] | None = None,
    ) -> str:
        """Generate text or schema-constrained JSON from the already exposed model."""
        # Single-model llama-server can ignore the model field. Check it before routing.
        if model not in {item.id for item in await self.models(timeout)}:
            raise APIError("The selected model is no longer exposed; update integration options")
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "task_result", "strict": True, "schema": schema},
            }
        data = await self._request("POST", "/chat/completions", timeout=timeout, payload=payload)
        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = message["content"]
            if choice["finish_reason"] != "stop":
                raise APIError("The completion was truncated or did not finish normally")
            if message.get("tool_calls") or message.get("refusal"):
                raise APIError("The model returned a tool call or refusal instead of task data")
            if not isinstance(content, str) or not content.strip():
                raise APIError("The model returned no task data")
            return content
        except (KeyError, IndexError, TypeError) as err:
            raise APIError("The server returned an invalid chat completion") from err
