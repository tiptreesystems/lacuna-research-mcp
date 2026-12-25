from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import httpx
import pytest
from mcp import Client

from lacuna_research_mcp import client, config, server, tools


@pytest.fixture(autouse=True)
def default_runtime_config(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_config = replace(config.DEFAULT_RUNTIME_CONFIG)
    monkeypatch.setattr(
        client,
        "RUNTIME",
        client.LacunaRuntime(runtime_config, configured_from_env=True),
    )


async def test_submit_lacuna_feedback_posts_json_through_mcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "recorded": True,
                "id": "fbk_0123456789abcdef",
                "subject": "Dao-AILab/flash-attention",
                "message": "Feedback recorded for review.",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:

        async def get_http_client() -> httpx.AsyncClient:
            return http_client

        monkeypatch.setattr(client, "get_http_client", get_http_client)
        async with Client(server.create_mcp()) as mcp_client:
            result = await mcp_client.call_tool(
                "submit_lacuna_feedback",
                {
                    "subject": "  Dao-AILab/flash-attention  ",
                    "content": "README.md also covers FlashAttention-2 (2307.08691).",
                    "task_context": "Tracing FlashAttention kernels to their original papers.",
                },
            )

    assert not result.is_error
    assert result.structured_content["recorded"] is True
    assert result.structured_content["id"] == "fbk_0123456789abcdef"
    assert captured == [
        (
            "POST",
            {
                "subject": "Dao-AILab/flash-attention",
                "content": "README.md also covers FlashAttention-2 (2307.08691).",
                "task_context": "Tracing FlashAttention kernels to their original papers.",
            },
        )
    ]


@pytest.mark.parametrize("status", [404, 405])
async def test_submit_lacuna_feedback_handles_unreleased_server_gracefully(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": "Not Found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:

        async def get_http_client() -> httpx.AsyncClient:
            return http_client

        monkeypatch.setattr(client, "get_http_client", get_http_client)
        result = await tools.submit_lacuna_feedback(
            subject="search_lacuna",
            content="Add an institution filter to paper search.",
        )

    assert result["recorded"] is False
    assert "does not accept feedback" in result["message"]


@pytest.mark.parametrize(
    ("subject", "content", "task_context", "expected"),
    [
        ("", "Valid feedback content", "", "subject must not be empty"),
        ("x" * 301, "Valid feedback content", "", "at most 300"),
        ("gsm8k", "ok", "", "at least 5"),
        ("gsm8k", "x" * 4001, "", "at most 4000"),
        ("gsm8k", "Valid feedback content", "x" * 1001, "at most 1000"),
        ("gsm8k", "Token hf_1234567890abcdef123456 leaked", "", "credential"),
        ("gsm8k", "See /Users/alice/project/run.py for logs", "", "local filesystem paths"),
        (
            "gsm8k",
            "Valid feedback content",
            "Running /Users/alice/eval.py",
            "local filesystem paths",
        ),
    ],
)
async def test_submit_lacuna_feedback_validation_rejects_bad_inputs(
    subject: str, content: str, task_context: str, expected: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        await tools.submit_lacuna_feedback(
            subject=subject, content=content, task_context=task_context
        )
