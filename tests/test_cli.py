from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import Any

import pytest

from lacuna_research_mcp import cli, client, config, server, tools
from lacuna_research_mcp.errors import LacunaMCPError


@pytest.fixture(autouse=True)
def default_runtime_config(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_config = replace(config.DEFAULT_RUNTIME_CONFIG)
    monkeypatch.setattr(
        client,
        "RUNTIME",
        client.LacunaRuntime(runtime_config, configured_from_env=True),
    )


def test_bare_and_serve_invocations_still_run_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class FakeApp:
        def run(self, *args: Any, **kwargs: Any) -> None:
            calls.append((args, kwargs))

    monkeypatch.setattr(server, "create_mcp", lambda: FakeApp())
    server.main([])
    server.main(["--transport", "streamable-http", "--port", "9000"])
    server.main(["serve", "--transport", "stdio"])

    assert calls == [
        ((), {}),
        (
            ("streamable-http",),
            {"host": "127.0.0.1", "port": 9000, "stateless_http": True, "json_response": True},
        ),
        ((), {}),
    ]


def test_version_and_help_output(capsys: pytest.CaptureFixture[str]) -> None:
    server.main(["--version"])
    out = capsys.readouterr().out
    assert config.PACKAGE_NAME in out
    assert config.PACKAGE_VERSION in out

    server.main(["--help"])
    help_out = capsys.readouterr().out
    for subcommand in ("leaderboard", "search", "paper", "resource", "schedule", "serve"):
        assert subcommand in help_out


def test_auto_format_switches_between_tty_markdown_and_piped_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_search(**kwargs: Any) -> dict[str, Any]:
        return {
            "total_results": 1,
            "results": [
                {
                    "id": "art_1",
                    "type": "paper",
                    "title": "FlashAttention",
                    "year": 2022,
                    "venue": "neurips",
                    "url": "https://lacuna.tiptreesystems.com/work/flashattention",
                }
            ],
        }

    monkeypatch.setattr(tools, "search_lacuna", fake_search)

    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    server.main(["search", "FlashAttention"])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["results"][0]["id"] == "art_1"

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    server.main(["search", "FlashAttention"])
    md = capsys.readouterr().out
    assert "# Search results (1 of 1)" in md
    assert "[FlashAttention](https://lacuna.tiptreesystems.com/work/flashattention)" in md

    server.main(["search", "FlashAttention", "--json", "--compact"])
    compact = capsys.readouterr().out.strip()
    assert "\n" not in compact
    assert json.loads(compact)["total_results"] == 1


@pytest.mark.parametrize(
    ("argv", "tool_name", "expected_subset"),
    [
        (
            [
                "search",
                "attention",
                "--type",
                "resource",
                "--resource-kind",
                "codebase",
                "--provider",
                "github",
                "--limit",
                "5",
            ],
            "search_lacuna",
            {
                "query": "attention",
                "search_type": "resource",
                "resource_kind": "codebase",
                "provider": "github",
                "limit": 5,
            },
        ),
        (
            ["benchmarks", "math", "--reproducible-only", "--limit", "3"],
            "search_benchmarks",
            {"query": "math", "reproducible_only": True, "limit": 3},
        ),
        (
            [
                "leaderboard",
                "gsm8k",
                "--max-params-b",
                "8",
                "--exclude-tool-assisted",
                "--limit",
                "4",
            ],
            "get_resource",
            {
                "resource_id_or_url": "gsm8k",
                "max_params_b": 8.0,
                "exclude_tool_assisted": True,
                "limit": 4,
            },
        ),
        (
            ["paper", "2205.14135", "--view", "fulltext", "--query", "tiling", "--no-resources"],
            "get_paper",
            {
                "artifact_id_or_url": "2205.14135",
                "view": "fulltext",
                "query": "tiling",
                "include_resources": False,
            },
        ),
        (
            ["resource", "Dao-AILab/flash-attention", "--view", "readme", "--max-chars", "1000"],
            "get_resource",
            {
                "resource_id_or_url": "Dao-AILab/flash-attention",
                "view": "readme",
                "max_chars": 1000,
            },
        ),
        (
            ["direction", "25171"],
            "get_direction",
            {"cluster_id_or_url": "25171", "view": "context"},
        ),
        (
            ["direction", "25171", "--papers", "--page", "2", "--limit", "10"],
            "get_direction_papers",
            {"cluster_id_or_url": "25171", "page": 2, "limit": 10, "view": "compact"},
        ),
        (
            ["hypothesis", "hyp_123", "--view", "full"],
            "get_hypothesis",
            {"hypothesis_id_or_url": "hyp_123", "view": "full"},
        ),
        (
            ["author", "aut_1", "--include-neighbors"],
            "get_author_context",
            {"author_id_or_url": "aut_1", "view": "context", "include_neighbors": True},
        ),
        (
            ["author", "aut_1", "--papers", "--limit", "12", "--offset", "5"],
            "get_author_papers",
            {"author_id_or_url": "aut_1", "limit": 12, "offset": 5},
        ),
        (
            ["author", "aut_1", "--directions"],
            "get_author_directions",
            {"author_id_or_url": "aut_1", "offset": 0},
        ),
        (
            ["author", "aut_1", "--neighbors", "--limit", "4"],
            "get_author_neighbors",
            {"author_id_or_url": "aut_1", "limit": 4},
        ),
        (
            ["venue", "d7bf22905bd6", "--year", "2025"],
            "get_venue_context",
            {"venue_key_or_url": "d7bf22905bd6", "year": 2025, "view": "context"},
        ),
        (
            ["institution", "inst_1"],
            "get_institution_context",
            {"institution_key_or_url": "inst_1", "view": "context"},
        ),
        (
            ["institution", "inst_1", "--authors", "--limit", "20"],
            "get_institution_authors",
            {"institution_key_or_url": "inst_1", "limit": 20, "offset": 0},
        ),
        (
            [
                "schedule",
                "--venue",
                "iclr",
                "--year",
                "2026",
                "--query",
                "diffusion",
                "--no-papers",
            ],
            "search_conference_schedule",
            {
                "venue": "iclr",
                "year": 2026,
                "query": "diffusion",
                "include_papers": False,
                "view": "search",
            },
        ),
    ],
)
def test_cli_subcommands_dispatch_to_tools(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    tool_name: str,
    expected_subset: dict[str, Any],
) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_tool(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {"ok": True, "tool": tool_name}

    monkeypatch.setattr(tools, tool_name, fake_tool)
    server.main([*argv, "--json"])

    assert len(captured) == 1
    for key, value in expected_subset.items():
        assert captured[0][key] == value
    assert json.loads(capsys.readouterr().out) == {"ok": True, "tool": tool_name}


def test_leaderboard_and_paper_markdown_formatting() -> None:
    board_md = cli.format_markdown(
        "leaderboard",
        {
            "title": "GSM8K",
            "url": "https://lacuna.tiptreesystems.com/benchmark/gsm8k",
            "facets": {"task": "mathematical-reasoning", "modality": "language"},
            "metrics": {"papers": 1340, "scores": 2990},
            "leaderboards": [
                {
                    "metric_label": "Accuracy",
                    "split": "test",
                    "scores": [
                        {
                            "method": "Qwen3-4B",
                            "value": 92.1,
                            "inferred_params_b": 4.0,
                            "year": 2025,
                            "title": "Qwen3 Technical Report",
                            "url": "https://lacuna.tiptreesystems.com/work/qwen3",
                        }
                    ],
                }
            ],
        },
    )
    assert "# GSM8K" in board_md
    assert "| Qwen3-4B | 92.1 | 4.0B | 2025 |" in board_md

    paper_md = cli.format_markdown(
        "paper",
        {
            "title": "FlashAttention",
            "authors": [{"name": "Tri Dao"}],
            "conference": "neurips",
            "year": 2022,
            "url": "https://lacuna.tiptreesystems.com/work/flashattention",
            "summary_markdown": "IO-aware exact attention.",
            "resources": [
                {
                    "title": "Dao-AILab/flash-attention",
                    "external_url": "https://github.com/Dao-AILab/flash-attention",
                    "kind": "codebase",
                }
            ],
        },
    )
    assert "# FlashAttention" in paper_md
    assert "IO-aware exact attention." in paper_md
    assert "Dao-AILab/flash-attention" in paper_md

    sched_md = cli.format_markdown(
        "schedule",
        {
            "venue": "NeurIPS",
            "year": 2026,
            "total": 1,
            "events": [
                {
                    "title": "Physical World Model",
                    "event_type": "workshop",
                    "hub": "Atlanta",
                    "day": "Sun Dec 13",
                    "url": "https://lacuna.tiptreesystems.com/venue/neurips/2026/event/137568",
                }
            ],
        },
    )
    assert "# NeurIPS 2026 Schedule" in sched_md
    assert "Physical World Model" in sched_md
    assert "```json" not in sched_md

    inst_md = cli.format_markdown(
        "institution",
        {
            "name": "Mila",
            "url": "https://lacuna.tiptreesystems.com/institution/mila",
            "authors_total": 435,
            "authors": [
                {
                    "name": "Glen Berseth",
                    "n_papers": 42,
                    "url": "https://lacuna.tiptreesystems.com/author/glen-berseth",
                }
            ],
        },
    )
    assert "# Mila" in inst_md
    assert "Glen Berseth" in inst_md
    assert "```json" not in inst_md


@pytest.mark.parametrize(
    "exc",
    [LacunaMCPError("Service unavailable", status_code=503), ValueError("Invalid limit")],
)
def test_cli_errors_exit_cleanly(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    async def boom(**_kwargs: Any) -> dict[str, Any]:
        raise exc

    monkeypatch.setattr(tools, "search_lacuna", boom)
    with pytest.raises(SystemExit, match=str(exc)):
        server.main(["search", "anything", "--json"])


def test_cli_leaderboard_forwards_has_code_and_has_weights(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_get_resource(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(tools, "get_resource", fake_get_resource)
    server.main(
        ["leaderboard", "gsm8k", "--max-params-b", "4", "--has-code", "--has-weights", "--json"]
    )
    assert len(captured) == 1
    assert captured[0]["max_params_b"] == 4.0
    assert captured[0]["has_code"] is True
    assert captured[0]["has_weights"] is True
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_note_cli_subcommand(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    async def fake_submit_note(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"recorded": True, "id": "nte_1234", "subject": kwargs["subject"]}

    monkeypatch.setattr(tools, "submit_lacuna_note", fake_submit_note)
    server.main(
        [
            "note",
            "gsm8k",
            "ThinkFuse uses a 200-example subsample.",
            "--task-context",
            "Auditing GSM8K",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert out["recorded"] is True
    assert captured == {
        "subject": "gsm8k",
        "content": "ThinkFuse uses a 200-example subsample.",
        "task_context": "Auditing GSM8K",
    }
