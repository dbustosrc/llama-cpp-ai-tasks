"""Exercise real HTTP serialization and failure behavior against a local server."""

import asyncio
import sys

import pytest
import pytest_socket
from aiohttp import ClientSession, web

from custom_components.llama_cpp_ai_tasks.client import (
    APIError,
    AuthenticationError,
    Client,
    normalize_url,
)


@pytest.fixture(autouse=True)
def allow_local_http():
    """Allow the loopback HTTP server under Home Assistant's socket guard."""
    if sys.platform != "win32":
        pytest_socket.enable_socket()
    yield
    if sys.platform != "win32":
        pytest_socket.disable_socket(allow_unix_socket=True)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://host",
        "http://user:secret@host",
        "http://host?key=secret",
        "http://host/#fragment",
        "http://host:invalid",
        "host:8080",
    ],
)
def test_invalid_url(url):
    with pytest.raises(ValueError):
        normalize_url(url)


def test_url_normalization():
    assert normalize_url(" http://llama-server.local:8080/ ") == "http://llama-server.local:8080/v1"
    assert normalize_url("https://host/proxy/v1/") == "https://host/proxy/v1"


async def test_discovery_and_completion(aiohttp_server):
    seen = []

    async def models(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        return web.json_response(
            {
                "data": [
                    {
                        "id": "vision",
                        "architecture": {
                            "input_modalities": ["text", "image"],
                            "output_modalities": ["text"],
                        },
                    },
                    {"id": "text"},
                    {"id": "audio", "architecture": {"output_modalities": ["audio"]}},
                    {"id": "decision-head", "architecture": {"output_modalities": ["decision"]}},
                ]
            }
        )

    async def completion(request):
        seen.append(await request.json())
        return web.json_response(
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]}
        )

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", completion)
    server = await aiohttp_server(app)
    async with ClientSession() as session:
        client = Client(session, str(server.make_url("/v1")), "test-key")
        found = await client.models()
        assert [(m.id, m.supports_images) for m in found] == [("vision", True), ("text", False)]
        assert (
            await client.complete(
                "vision",
                [{"role": "user", "content": "hello"}],
                max_tokens=128,
                temperature=0,
                enable_thinking=False,
                timeout=10,
                schema={"type": "object"},
            )
            == '{"ok":true}'
        )
        payload = seen[0]
        assert payload["max_tokens"] == 128
        assert payload["stream"] is False
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["response_format"]["json_schema"]["strict"] is True
        with pytest.raises(APIError, match="no longer exposed"):
            await client.complete(
                "removed", [], max_tokens=128, temperature=0, enable_thinking=False, timeout=10
            )
        assert len(seen) == 1


@pytest.mark.parametrize(
    "status,error",
    [(401, AuthenticationError), (403, AuthenticationError), (500, APIError), (302, APIError)],
)
async def test_http_errors_no_redirect_or_retry(aiohttp_server, status, error):
    calls = []

    async def handler(request):
        calls.append(request.path)
        return web.Response(status=status, headers={"Location": "http://example.com"})

    app = web.Application()
    app.router.add_get("/v1/models", handler)
    server = await aiohttp_server(app)
    async with ClientSession() as session:
        with pytest.raises(error):
            await Client(session, str(server.make_url("/v1"))).models()
    assert calls == ["/v1/models"]


async def test_timeout(aiohttp_server):
    async def handler(request):
        await asyncio.sleep(0.1)
        return web.json_response({"data": []})

    app = web.Application()
    app.router.add_get("/v1/models", handler)
    server = await aiohttp_server(app)
    async with ClientSession() as session:
        with pytest.raises(APIError, match="timeout"):
            await Client(session, str(server.make_url("/v1"))).models(timeout=0.01)


@pytest.mark.parametrize(
    "response",
    [
        {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]},
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "", "reasoning_content": "unfinished"},
                }
            ]
        },
        {"choices": [{"finish_reason": "stop", "message": {"content": "x", "tool_calls": [{}]}}]},
        {"choices": []},
    ],
)
async def test_invalid_completion(aiohttp_server, response):
    async def models(request):
        return web.json_response({"data": [{"id": "test"}]})

    async def completion(request):
        return web.json_response(response)

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", completion)
    server = await aiohttp_server(app)
    async with ClientSession() as session:
        with pytest.raises(APIError):
            await Client(session, str(server.make_url("/v1"))).complete(
                "test", [], max_tokens=128, temperature=0, enable_thinking=False, timeout=10
            )
