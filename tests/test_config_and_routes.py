"""Config loading and complete() failover against example routes."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crossroute_mcp.config import (  # noqa: E402
    CONFIG_ENV,
    TIMEOUT_ENV,
    load_config,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "config.example.json"


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    calls: list[str] = []

    def __init__(self, timeout: object = None) -> None:
        pass

    async def __aenter__(self) -> "_FakeClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def post(
        self,
        url: str,
        headers: dict | None = None,
        json: dict | None = None,
    ) -> _FakeResponse:
        _FakeClient.calls.append(url)
        if "provider-a.example" in url:
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": "hello from provider-a"}}]},
            )
        return _FakeResponse(
            200,
            {
                "content": [{"type": "text", "text": "hello from provider-b"}],
                "usage": {"input_tokens": 3, "output_tokens": 4},
            },
        )


class ConfigAndRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["PROVIDER_A_API_KEY"] = "test-key-a"
        os.environ["PROVIDER_B_API_KEY"] = "test-key-b"

    def test_example_config_loads(self) -> None:
        cfg = load_config(EXAMPLE)
        self.assertEqual(CONFIG_ENV, "CROSSROUTE_CONFIG")
        self.assertEqual(TIMEOUT_ENV, "CROSSROUTE_TIMEOUT_SEC")
        self.assertIn("provider-a", cfg.routes)
        self.assertIn("provider-b", cfg.routes)
        public = cfg.list_public_routes()
        blob = json.dumps(public)
        self.assertNotIn("PROVIDER_A_API_KEY", blob)
        self.assertNotIn("example/v1", blob)  # base URLs omitted
        names = {item["name"] for item in public}
        self.assertEqual(names, {"provider-a", "provider-b"})

    def test_complete_success_on_entry_route(self) -> None:
        from crossroute_mcp import clients

        cfg = load_config(EXAMPLE)
        _FakeClient.calls = []

        async def run() -> dict:
            with patch.object(httpx, "AsyncClient", _FakeClient):
                return await clients.complete(
                    cfg,
                    route_name="provider-a",
                    prompt="Say hello in one short sentence.",
                    model="example-model",
                    cross_route=True,
                )

        result = asyncio.run(run())
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["route"], "provider-a")
        self.assertFalse(result["cross_route_used"])
        self.assertEqual(result["attempted_routes"], ["provider-a"])
        self.assertTrue(any("provider-a.example" in url for url in _FakeClient.calls))
        self.assertTrue(all("provider-b.example" not in url for url in _FakeClient.calls))

    def test_http_200_error_body_fails_over(self) -> None:
        from crossroute_mcp import clients

        cfg = load_config(EXAMPLE)

        class ErrorBodyClient(_FakeClient):
            async def post(
                self,
                url: str,
                headers: dict | None = None,
                json: dict | None = None,
            ) -> _FakeResponse:
                _FakeClient.calls.append(url)
                if "provider-a.example" in url:
                    return _FakeResponse(
                        200,
                        {"error": {"message": "model unavailable", "type": "invalid_request_error"}},
                    )
                return _FakeResponse(
                    200,
                    {
                        "content": [{"type": "text", "text": "hello from provider-b"}],
                        "usage": {"input_tokens": 3, "output_tokens": 4},
                    },
                )

        _FakeClient.calls = []

        async def run() -> dict:
            with patch.object(httpx, "AsyncClient", ErrorBodyClient):
                return await clients.complete(
                    cfg,
                    route_name="provider-a",
                    prompt="Say hello in one short sentence.",
                    model="example-model",
                    cross_route=True,
                )

        result = asyncio.run(run())
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["route"], "provider-b")
        self.assertTrue(result["cross_route_used"])
        self.assertNotIn("model unavailable", result["text"])

    def test_unknown_route_does_not_call_the_network(self) -> None:
        from crossroute_mcp import clients

        cfg = load_config(EXAMPLE)
        _FakeClient.calls = []

        async def run() -> dict:
            with patch.object(httpx, "AsyncClient", _FakeClient):
                return await clients.complete(
                    cfg,
                    route_name="missing-route",
                    prompt="Say hello in one short sentence.",
                )

        result = asyncio.run(run())
        self.assertFalse(result["ok"])
        self.assertEqual(_FakeClient.calls, [])
        self.assertTrue(result["suggest_local_fallback"])
        self.assertEqual(result["attempted_routes"], [])


if __name__ == "__main__":
    unittest.main()
