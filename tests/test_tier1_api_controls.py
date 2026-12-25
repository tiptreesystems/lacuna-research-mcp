"""Tests for Tier-1 agent-control views, filters, and argument tolerances."""

from __future__ import annotations

from typing import Any

import pytest

from lacuna_research_mcp import ids, tools
from lacuna_research_mcp.errors import LacunaMCPError


def test_prefixed_external_resource_refs_accept_all_common_prefixes() -> None:
    assert ids.extract_external_resource_ref("dataset:org/ds") == ("dataset:org/ds", "org/ds")
    assert ids.extract_external_resource_ref("datasets:org/ds") == ("datasets:org/ds", "org/ds")
    assert ids.extract_external_resource_ref("model:org/m") == ("model:org/m", "org/m")
    assert ids.extract_external_resource_ref("space:org/sp") == ("space:org/sp", "org/sp")
    assert ids.extract_external_resource_ref("repo:org/r") == ("repo:org/r", "org/r")


async def test_resource_symbols_and_config_views(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        return {"id": "art_liger", "symbols": []}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_resource(
        "art_liger",
        view="symbols",
        path="src/liger_kernel",
        query="CrossEntropy",
        limit=25,
        offset=5,
    )
    await tools.get_resource("art_liger", view="config")

    assert seen == [
        (
            "/api/v1/resources/art_liger/symbols",
            {"limit": 25, "offset": 5, "path": "src/liger_kernel", "q": "CrossEntropy"},
        ),
        ("/api/v1/resources/art_liger/config", None),
    ]


async def test_benchmark_views_overview_scores_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        return {
            "benchmark": {"id": "bmk_coco", "name": "COCO", "url": "/benchmark/coco"},
            "cohort_summary": [{"task": "object-detection", "scores_total": 42}],
            "observations": {"total": 10, "items": []},
            "reproducible_baseline": {"base_model": "qwen"},
        }

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    ov = await tools.get_resource("coco", view="overview")
    sc = await tools.get_resource("coco", view="scores", limit=15, offset=15)
    bl = await tools.get_resource("coco", view="baseline")

    assert ov["view"] == "overview"
    assert sc["view"] == "scores"
    assert bl["view"] == "baseline"
    assert [p["view"] for _, p in seen if p] == ["overview", "scores", "baseline"]
    assert seen[1][1]["include_quotes"] is True


async def test_direction_papers_forwards_filters_and_sort(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/clusters/42/papers"
        captured.update(params or {})
        return {"papers": [], "total": 0}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_direction_papers(
        42,
        query="diffusion",
        sort="citations",
        date_from="2025-01",
        date_to="2026-12",
        venue="ICLR",
        include_abstract=True,
        limit=15,
    )

    assert captured == {
        "page": 1,
        "limit": 15,
        "view": "compact",
        "q": "diffusion",
        "sort": "citations",
        "date_from": "2025-01",
        "date_to": "2026-12",
        "venue": "ICLR",
        "include_abstract": True,
    }


async def test_author_context_profile_view_and_name_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        if path == "/api/v1/context/author/Chelsea%20Finn":
            raise LacunaMCPError("404", status_code=404, detail="Author not found")
        if path == "/api/v1/search":
            return {"results": [{"id": "aut_cfinn", "name": "Chelsea Finn", "n_papers": 150}]}
        return {"type": "author", "view": "profile", "available": True, "content": "Bio..."}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    res = await tools.get_author_context("Chelsea Finn", view="profile", offset=0, max_chars=5000)

    assert res["author_id"] == "aut_cfinn"
    assert res["resolved_from_name"] == "Chelsea Finn"
    assert seen[-1] == (
        "/api/v1/context/author/aut_cfinn",
        {"view": "profile", "include_neighbors": False, "offset": 0, "max_chars": 5000},
    )


async def test_conference_schedule_views_overview_sessions_papers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_views: list[str] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/venues/neurips/2026/schedule"
        assert params is not None
        seen_views.append(params["view"])
        return {"events": [], "papers": []}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    for v in ("overview", "sessions", "papers"):
        await tools.search_conference_schedule(venue="neurips", year=2026, view=v)  # type: ignore[arg-type]

    assert seen_views == ["overview", "sessions", "papers"]


async def test_benchmark_compact_preserves_scores_total_and_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {
            "benchmark": {"id": "bmk_coco", "name": "COCO", "url": "/benchmark/coco"},
            "cohorts": [
                {
                    "task": "object-detection",
                    "metric_key": "box_ap",
                    "metric_label": "Box AP",
                    "higher_is_better": True,
                    "points_total": 283,
                    "points_offset": 5,
                    "next_points_offset": 10,
                    "points": [
                        {"method": "M6", "value": 61.0},
                        {"method": "M7", "value": 60.5},
                    ],
                }
            ],
            "observations": {"total": 283, "items": []},
        }

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    res = await tools.get_resource("coco", view="context", limit=5, offset=5)
    lb = res["leaderboards"][0]
    assert lb["scores_total"] == 283
    assert lb["scores_offset"] == 5
    assert lb["next_scores_offset"] == 10
    assert [s["method"] for s in lb["scores"]] == ["M6", "M7"]


async def test_schedule_forwards_include_breaks_and_direction_multi_venue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        return {"events": [], "papers": [], "total": 0}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_conference_schedule(
        venue="neurips", year=2026, view="sessions", include_breaks=True
    )
    await tools.get_direction_papers(42, venue=["ICLR", "NeurIPS"])

    assert seen[0][1] is not None and seen[0][1]["include_breaks"] is True
    assert seen[1][1] is not None and seen[1][1]["venue"] == "ICLR,NeurIPS"


async def test_author_and_institution_preserve_canonical_id_on_direct_200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if "/authors/" in path:
            return {"author_id": "aut_cfinn123", "papers": [], "papers_total": 0}
        if "/context/author/" in path:
            return {"type": "author", "id": "aut_cfinn123", "name": "Chelsea Finn"}
        return {"type": "institution", "id": "4dcec9f61a19", "name": "Mila"}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    papers = await tools.get_author_papers("Chelsea Finn", limit=5)
    ctx = await tools.get_author_context("Chelsea Finn")
    inst = await tools.get_institution_context("Mila")

    assert papers["author_id"] == "aut_cfinn123"
    assert papers["resolved_from_name"] == "Chelsea Finn"
    assert ctx["author_id"] == "aut_cfinn123"
    assert ctx["resolved_from_name"] == "Chelsea Finn"
    assert inst["institution_key"] == "4dcec9f61a19"
    assert inst["resolved_from_name"] == "Mila"
