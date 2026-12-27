"""Offline tests for examples/sota_table.py."""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sota = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/sota_table.py"))
build_sota_table = sota["build_sota_table"]
call_json = sota["call_json"]
render_markdown_table = sota["render_markdown_table"]
select_leaderboard = sota["select_leaderboard"]


def test_select_leaderboard_prefers_first_non_empty_cohort() -> None:
    empty = {"metric_label": "F1", "scores": []}
    populated = {"metric_label": "Accuracy", "scores": [{"method": "M1", "value": 90.0}]}
    assert select_leaderboard({"title": "GSM8K", "leaderboards": [empty, populated]}) == populated

    with pytest.raises(ValueError, match="No leaderboard cohorts"):
        select_leaderboard({"title": "GSM8K", "leaderboards": []})


async def test_build_sota_table_attaches_quotes_and_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def __init__(self, _server: Any, **_kwargs: Any) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            self.calls.append((name, arguments))
            if name == "get_resource":
                payload: dict[str, Any] = {
                    "resource_id": "bmk_gsm8k",
                    "title": "GSM8K",
                    "url": "https://lacuna.tiptreesystems.com/benchmark/gsm8k",
                    "metrics": {"papers": 1340, "scores": 2990},
                    "leaderboards": [
                        {
                            "task": "mathematical-reasoning",
                            "metric_label": "Top-1 Accuracy",
                            "split": "test",
                            "regime": "0-shot",
                            "scores": [
                                {
                                    "paper_id": "art_p1",
                                    "title": "Model One Paper",
                                    "year": 2026,
                                    "method": "ModelOne-7B",
                                    "value": 94.2,
                                    "params_b": 7.0,
                                    "source_url": "https://lacuna.tiptreesystems.com/work/model-one",
                                    "resources": {
                                        "code": [
                                            {
                                                "title": "org/model-one",
                                                "url": "https://github.com/org/model-one",
                                            }
                                        ]
                                    },
                                },
                                {
                                    "paper_id": "art_p1",
                                    "title": "Model One Paper",
                                    "year": 2026,
                                    "method": "ModelOne-4B",
                                    "value": 91.0,
                                },
                            ],
                        }
                    ],
                }
            elif arguments.get("view") == "benchmarks":
                payload = {
                    "proposed": [
                        {
                            "raw_benchmark": "GSM8K",
                            "method": "ModelOne-7B",
                            "value": "94.2",
                            "evidence": {"source_quote": "ModelOne-7B achieves 94.2 on GSM8K."},
                        }
                    ],
                    "protocol_compute": {"hardware": "A100", "num_gpus": 4},
                }
            else:
                payload = {
                    "title": "Model One Paper",
                    "year": 2026,
                    "url": "https://lacuna.tiptreesystems.com/work/model-one",
                    "resources": [
                        {
                            "title": "org/model-one-weights",
                            "external_url": "https://huggingface.co/org/model-one",
                            "kind": "model",
                        }
                    ],
                }
            return SimpleNamespace(is_error=False, structured_content=payload, content=[])

    monkeypatch.setitem(build_sota_table.__globals__, "Client", FakeClient)
    report = await build_sota_table("gsm8k", max_params_b=8.0, max_papers=3)

    assert report["benchmark"]["name"] == "GSM8K"
    assert len(report["audited_entries"]) == 1
    entry = report["audited_entries"][0]
    assert entry["method"] == "ModelOne-7B"
    assert entry["source_quote"] == "ModelOne-7B achieves 94.2 on GSM8K."
    assert len(entry["resources"]) == 2

    markdown = render_markdown_table(report)
    assert "# GSM8K · Top-1 Accuracy · test · 0-shot" in markdown
    assert "ModelOne-7B" in markdown
    assert "https://github.com/org/model-one" in markdown
    assert "ModelOne-7B achieves 94.2 on GSM8K." in markdown


async def test_build_sota_table_validates_max_papers() -> None:
    with pytest.raises(ValueError, match="between 1 and 10"):
        await build_sota_table("gsm8k", max_papers=0)


async def test_call_json_surfaces_tool_errors() -> None:
    class ErrorClient:
        async def call_tool(self, _name: str, _arguments: dict[str, Any]) -> Any:
            return SimpleNamespace(
                is_error=True,
                structured_content=None,
                content=[SimpleNamespace(type="text", text="Rate limit exceeded")],
            )

    with pytest.raises(RuntimeError, match="Rate limit exceeded"):
        await call_json(ErrorClient(), "get_resource", {})
