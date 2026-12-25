from __future__ import annotations

from typing import Any

import pytest

from lacuna_research_mcp import config, tools


def test_search_type_aliases_and_invalid_values() -> None:
    assert tools._normalize_search_type("papers") == "paper"
    assert tools._normalize_search_type("directions") == "cluster"
    assert tools._normalize_search_type("") == "all"
    assert tools._normalize_search_type(None) == "all"

    with pytest.raises(ValueError, match="Invalid search_type 'foo'"):
        tools._normalize_search_type("foo")


def test_search_ranking_profile_defaults_aliases_and_invalid_values() -> None:
    assert tools._normalize_ranking_profile(None, "paper") == "default"
    assert tools._normalize_ranking_profile("", "paper") == "default"
    assert tools._normalize_ranking_profile(None, "all") == "default"
    assert tools._normalize_ranking_profile("lexical", "paper") == "default"
    assert tools._normalize_ranking_profile("bm25", "paper") == "bm25_title_abstract"
    assert tools._normalize_ranking_profile("semantic", "paper") == "semantic"

    with pytest.raises(ValueError, match="Invalid ranking_profile 'hybrid'"):
        tools._normalize_ranking_profile("hybrid", "paper")


def test_search_ranking_profile_type_compatibility() -> None:
    assert tools._normalize_ranking_profile("semantic", "all") == "semantic"
    assert tools._normalize_ranking_profile("lexical", "author") == "default"

    with pytest.raises(ValueError, match="not supported for search_type 'author'"):
        tools._normalize_ranking_profile("bm25", "author")
    with pytest.raises(ValueError, match="not supported for search_type 'institution'"):
        tools._normalize_ranking_profile("bm25_title_abstract", "institution")


@pytest.mark.parametrize(
    "search_type",
    ["all", "paper", "cluster", "hypothesis", "venue", "resource"],
)
def test_bm25_profile_accepts_every_supported_search_type(search_type: str) -> None:
    assert tools._normalize_ranking_profile("bm25", search_type) == "bm25_title_abstract"


@pytest.mark.parametrize(
    "search_type",
    ["author", "institution", "cluster", "hypothesis", "venue", "benchmark"],
)
def test_semantic_profile_rejects_every_unsupported_search_type(search_type: str) -> None:
    with pytest.raises(
        ValueError,
        match="fall back to substring search and silently ignore the requested ranking profile",
    ):
        tools._normalize_ranking_profile("semantic", search_type)


async def test_search_rejects_unsupported_profile_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise AssertionError("api_payload should not be called")

    monkeypatch.setattr(tools, "api_payload", fail_api_payload)

    with pytest.raises(ValueError, match="not supported for search_type 'author'"):
        await tools.search_lacuna("smith", search_type="authors", ranking_profile="semantic")


def test_search_sort_normalization_and_invalid_values() -> None:
    assert tools._normalize_sort(None) == "relevance"
    assert tools._normalize_sort("") == "relevance"
    assert tools._normalize_sort("relevance") == "relevance"
    assert tools._normalize_sort("Year_Desc") == "year_desc"
    assert tools._normalize_sort("year_asc") == "year_asc"
    assert tools._normalize_sort("date") == "year_desc"
    assert tools._normalize_sort("newest") == "year_desc"
    assert tools._normalize_sort("oldest") == "year_asc"

    with pytest.raises(ValueError, match="Invalid sort 'bogus'"):
        tools._normalize_sort("bogus")


@pytest.mark.parametrize("sort", ["year_desc", "year_asc"])
async def test_search_rejects_semantic_year_sort_before_api_call(
    monkeypatch: pytest.MonkeyPatch, sort: str
) -> None:
    async def fail_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise AssertionError("api_payload should not be called")

    monkeypatch.setattr(tools, "api_payload", fail_api_payload)

    with pytest.raises(ValueError, match="not supported with ranking_profile 'semantic'"):
        await tools.search_lacuna(
            "graph retrieval", search_type="paper", ranking_profile="semantic", sort=sort
        )


def test_search_fields_normalization_and_invalid_values() -> None:
    assert tools._normalize_fields(None, "paper") is None
    assert tools._normalize_fields("", "paper") is None
    assert tools._normalize_fields("   ", "paper") is None
    assert tools._normalize_fields("title,abstract", "paper") == "title,abstract"
    assert tools._normalize_fields(" Title^4 , Abstract ", "paper") == "title^4,abstract"
    assert tools._normalize_fields("summary,concepts,venue", "paper") == "summary,concepts,venue"
    assert tools._normalize_fields("title^100", "paper") == "title^100"
    # search_type "all" spans every type, so all fields are accepted.
    assert tools._normalize_fields("name,top_names,venue", "all") == "name,top_names,venue"

    # Unknown field names fall back cleanly to default fields (None).
    assert tools._normalize_fields("titel^2", "paper") is None
    with pytest.raises(ValueError, match="weight must be a finite positive number"):
        tools._normalize_fields("title^0", "paper")
    with pytest.raises(ValueError, match="weight must be a finite positive number"):
        tools._normalize_fields("title^-3", "paper")
    with pytest.raises(ValueError, match="weight must be a finite positive number"):
        tools._normalize_fields("title^abc", "paper")
    with pytest.raises(ValueError, match="weight must be a finite positive number"):
        tools._normalize_fields("title^inf", "paper")
    with pytest.raises(ValueError, match="weight must be <= 100"):
        tools._normalize_fields("title^101", "paper")


def test_search_fields_tolerate_cross_type_aliases() -> None:
    # 'name' aliases to 'title' on paper documents; 'top_names' is dropped.
    assert tools._normalize_fields("name", "paper") == "title"
    assert tools._normalize_fields("top_names^3,name", "paper") == "title"
    assert tools._normalize_fields("name,abstract", "author") == "name"
    assert tools._normalize_fields("title,name", "paper") == "title"

    assert tools._normalize_fields("name", "author") == "name"
    assert tools._normalize_fields("top_names", "cluster") == "top_names"
    assert tools._normalize_fields("title^2,venue", "venue") == "title^2,venue"


async def test_search_rejects_semantic_fields_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise AssertionError("api_payload should not be called")

    monkeypatch.setattr(tools, "api_payload", fail_api_payload)

    with pytest.raises(ValueError, match="not supported with ranking_profile 'semantic'"):
        await tools.search_lacuna(
            "graph retrieval",
            search_type="paper",
            ranking_profile="semantic",
            fields="title^4,abstract",
        )


async def test_search_rejects_invalid_field_weights_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise AssertionError("api_payload should not be called")

    monkeypatch.setattr(tools, "api_payload", fail_api_payload)

    with pytest.raises(ValueError, match="weight must be a finite positive number"):
        await tools.search_lacuna("graph retrieval", search_type="paper", fields="title^0")


async def test_search_passes_normalized_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_params: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert params is not None
        captured_params.update(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna("graph retrieval", search_type="paper", fields=" Title^4 , Abstract ")

    assert captured_params["fields"] == "title^4,abstract"


async def test_search_passes_year_sort_with_default_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_params: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert params is not None
        seen_params.update(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna("graph retrieval", search_type="paper", sort="year_desc")

    assert seen_params["sort"] == "year_desc"
    assert seen_params["ranking_profile"] == "default"


async def test_search_accepts_explicit_paper_ranking_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_params: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/search"
        assert params is not None
        captured_params.update(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna(
        "attention is all you need",
        search_type="paper",
        ranking_profile="lexical",
    )

    assert captured_params["ranking_profile"] == "default"


async def test_search_passes_inclusive_date_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_params: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/search"
        assert params is not None
        captured_params.update(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna(
        "alignment",
        search_type="papers",
        date_from="2020",
        date_to="2022-03",
    )

    assert captured_params["date_from"] == "2020"
    assert captured_params["date_to"] == "2022-03"
    assert "year_from" not in captured_params
    assert "year_to" not in captured_params


async def test_search_passes_author_constraint(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_params: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/search"
        assert params is not None
        captured_params.update(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna(
        "representation learning",
        search_type="papers",
        author_id_or_url="/author/yoshua-bengio/aut_93a4/papers.html",
    )

    assert captured_params["author_id"] == "aut_93a4"


async def test_search_rejects_author_constraint_for_non_papers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise AssertionError("api_payload should not be called")

    monkeypatch.setattr(tools, "api_payload", fail_api_payload)

    with pytest.raises(ValueError, match="requires search_type='paper'"):
        await tools.search_lacuna(
            "representation learning",
            search_type="all",
            author_id_or_url="aut_93a4",
        )


async def test_detail_ids_are_quoted_in_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []
    captured_params: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append(path)
        captured_params.append(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_paper("art_ok/extra?debug=1")
    await tools.get_venue_context("venue_ok/2025?debug=1")
    await tools.get_institution_context("inst_ok/extra?debug=1")

    assert captured == [
        "/api/v1/context/paper/art_ok%2Fextra%3Fdebug%3D1",
        "/api/v1/context/venue/venue_ok%2F2025%3Fdebug%3D1",
        "/api/v1/context/institution/inst_ok%2Fextra%3Fdebug%3D1",
    ]
    # venue/institution context now default to the compact server view.
    assert captured_params == [
        {"view": "compact", "include_resources": True},
        {"view": "compact"},
        {"view": "compact"},
    ]


async def test_paper_views_map_to_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []
    captured_params: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append(path)
        captured_params.append(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    views = ("context", "full", "preview", "blog", "figures", "concepts", "neighbors")
    payloads = [await tools.get_paper("art_ok/extra?debug=1", view=v) for v in views]

    assert captured == [
        "/api/v1/context/paper/art_ok%2Fextra%3Fdebug%3D1",
        "/api/v1/papers/art_ok%2Fextra%3Fdebug%3D1",
        "/api/v1/papers/art_ok%2Fextra%3Fdebug%3D1/preview",
        "/api/v1/papers/art_ok%2Fextra%3Fdebug%3D1/blog",
        "/api/v1/papers/art_ok%2Fextra%3Fdebug%3D1/figures",
        "/api/v1/papers/art_ok%2Fextra%3Fdebug%3D1/concepts",
        "/api/v1/papers/art_ok%2Fextra%3Fdebug%3D1/neighbors",
    ]
    assert captured_params == [
        {"view": "compact", "include_resources": True},
        {"include_resources": True},
        None,
        None,
        None,
        None,
        None,
    ]
    assert all(payload["artifact_id"] == "art_ok/extra?debug=1" for payload in payloads)


async def test_direction_views_map_to_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []
    captured_params: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append(path)
        captured_params.append(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    payloads = [await tools.get_direction(17311, view=v) for v in ("context", "full")]

    assert captured == [
        "/api/v1/context/direction/17311",
        "/api/v1/clusters/17311",
    ]
    assert captured_params == [{"view": "compact"}, None]
    assert all(payload["cluster_id"] == 17311 for payload in payloads)


async def test_invalid_view_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Invalid view 'foo'"):
        await tools.get_paper("art_abc", view="foo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid view 'foo'"):
        await tools.get_direction(17311, view="foo")  # type: ignore[arg-type]


async def test_url_derived_ids_are_unquoted_before_api_path_quoting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append(path)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_venue_context(f"{config.DEFAULT_SITE_URL}/venue/ACM%2FSIGIR/2024")
    await tools.get_institution_context(f"{config.DEFAULT_SITE_URL}/institution/ACME%2FResearch")

    assert captured == [
        "/api/v1/context/venue/ACM%2FSIGIR/2024",
        "/api/v1/context/institution/ACME%2FResearch",
    ]


async def test_hypothesis_full_view_uses_version_endpoint_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append(("payload", path))
        return {"versions": []}

    async def fail_api_object(path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise AssertionError(f"full hypothesis view must not fetch context: {path} {params}")

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)
    monkeypatch.setattr(tools, "api_object", fail_api_object)

    payload = await tools.get_hypothesis("abc/def?debug=1", view="full")

    assert captured == [("payload", "/api/v1/hypotheses/abc%2Fdef%3Fdebug%3D1")]
    assert "_mcp_meta" not in payload
    assert payload["hypothesis_id"] == "abc/def?debug=1"


async def test_hypothesis_context_view_single_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_object(path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        captured.append((path, params))
        return {"summary_markdown": "body", "directions": []}

    def fail_payload(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("compact hypothesis context must not hit the versions endpoint")

    monkeypatch.setattr(tools, "api_object", fake_api_object)
    monkeypatch.setattr(tools, "api_payload", fail_payload)

    payload = await tools.get_hypothesis("abc/def?debug=1")

    assert captured == [("/api/v1/context/hypothesis/abc%2Fdef%3Fdebug%3D1", {"view": "compact"})]
    assert payload["hypothesis_id"] == "abc/def?debug=1"
    assert "versions" not in payload


async def test_direction_papers_view_maps_to_server_param(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/clusters/17311/papers"
        captured.append(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_direction_papers(17311)
    await tools.get_direction_papers(17311, view="full")

    assert captured[0]["view"] == "compact"
    assert captured[1]["view"] == "complete"


async def test_paper_context_figure_limit_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_paper("art_ok", figure_limit=0)
    await tools.get_paper("art_ok")

    assert captured[0] == {"view": "compact", "figure_limit": 0, "include_resources": True}
    assert captured[1] == {"view": "compact", "include_resources": True}


async def test_paper_context_rejects_negative_figure_limit() -> None:
    with pytest.raises(ValueError, match="figure_limit must be greater than or equal to 0"):
        await tools.get_paper("art_ok", figure_limit=-1)


async def test_author_context_full_passes_through_server_bounded_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/context/author/aut_1"
        assert params == {"view": "complete", "include_neighbors": False}
        return {
            "author": {
                "papers": list(range(3)),
                "levels": {"cluster": list(range(3))},
            }
        }

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    payload = await tools.get_author_context("aut_1", view="full")

    assert payload["author"]["papers"] == [0, 1, 2]
    assert payload["author"]["levels"]["cluster"] == [0, 1, 2]
    assert "truncated" not in payload
    assert payload["author_id"] == "aut_1"


async def test_author_context_compact_skips_local_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/context/author/aut_1"
        captured.append(params)
        # Server compact shape: no nested author block, capped server-side.
        return {"papers": list(range(3)), "impact_directions": []}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    payload = await tools.get_author_context("aut_1")

    assert captured == [
        {
            "view": "compact",
            "include_neighbors": False,
            "papers_limit": 10,
            "directions_limit": 8,
        }
    ]
    # MCP-side truncation is skipped in compact mode, so papers are untouched and
    # the verbose truncation metadata is not added.
    assert payload["papers"] == [0, 1, 2]
    assert "papers_total" not in payload
    assert "truncated" not in payload
    assert payload["author_id"] == "aut_1"


@pytest.mark.parametrize("view", ("context", "full"))
async def test_author_context_forwards_include_neighbors(
    monkeypatch: pytest.MonkeyPatch,
    view: str,
) -> None:
    captured: list[dict[str, Any] | None] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/context/author/aut_1"
        captured.append(params)
        return {}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.get_author_context("aut_1", view=view, include_neighbors=True)

    if view == "context":
        expected_params: dict[str, Any] = {
            "view": "compact",
            "include_neighbors": True,
            "papers_limit": 10,
            "directions_limit": 8,
        }
    else:
        expected_params = {"view": "complete", "include_neighbors": True}
    assert captured == [expected_params]


@pytest.mark.parametrize(
    ("tool", "route"),
    (
        (tools.get_author_papers, "papers"),
        (tools.get_author_directions, "directions"),
    ),
)
async def test_author_collection_tools_forward_pagination(
    monkeypatch: pytest.MonkeyPatch,
    tool,
    route: str,
) -> None:
    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == f"/api/v1/authors/aut_1%2Fextra/{route}"
        assert params == {"limit": 25, "offset": 50}
        return {route: [], f"{route}_total": 80}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    payload = await tool("aut_1/extra", limit=25, offset=50)

    assert payload["author_id"] == "aut_1/extra"


async def test_author_neighbors_forwards_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/authors/aut_1%2Fextra/neighbors"
        assert params == {"limit": 3, "offset": 6}
        return {"neighbors": [], "neighbors_total": 9}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    payload = await tools.get_author_neighbors("aut_1/extra", limit=3, offset=6)

    assert payload["author_id"] == "aut_1/extra"


@pytest.mark.parametrize(
    "tool",
    (tools.get_author_papers, tools.get_author_directions, tools.get_author_neighbors),
)
@pytest.mark.parametrize(
    ("limit", "offset", "message"),
    (
        (0, 0, "limit must be between"),
        (201, 0, "limit must be between"),
        (50, -1, "offset must be greater than or equal to 0"),
    ),
)
async def test_author_collection_tools_reject_invalid_pagination(
    tool,
    limit: int,
    offset: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        await tool("aut_1", limit=limit, offset=offset)


async def test_institution_authors_forwards_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/institutions/graph%2Flab/authors"
        assert params == {"limit": 25, "offset": 50}
        return {"authors": [], "authors_total": 80}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    payload = await tools.get_institution_authors("graph/lab", limit=25, offset=50)

    assert payload["institution_key"] == "graph/lab"


@pytest.mark.parametrize(
    ("limit", "offset", "message"),
    (
        (0, 0, "limit must be between"),
        (201, 0, "limit must be between"),
        (50, -1, "offset must be greater than or equal to 0"),
    ),
)
async def test_institution_authors_rejects_invalid_pagination(
    limit: int,
    offset: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        await tools.get_institution_authors("graph_lab", limit=limit, offset=offset)


async def test_benchmark_tools_and_search_type(monkeypatch: pytest.MonkeyPatch) -> None:
    from lacuna_research_mcp.ids import extract_benchmark_identifier

    assert extract_benchmark_identifier("smellnet") == "smellnet"
    assert (
        extract_benchmark_identifier("https://lacuna.tiptreesystems.com/benchmark/smellnet/md")
        == "smellnet"
    )
    assert tools._normalize_search_type("benchmarks") == "benchmark"

    calls: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        calls.append((path, params))
        if path == "/api/v1/benchmarks":
            return {"items": [{"slug": "smellnet", "paper_count": 2}], "total": 1}
        return {
            "benchmark": {"slug": "smellnet", "paper_count": 2},
            "cohorts": [],
            "observations": {"items": [], "total": 0},
        }

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    res_list = await tools.search_benchmarks("SmellNet classification", sort="trending", limit=10)
    assert res_list["items"][0]["slug"] == "smellnet"
    assert calls[0] == (
        "/api/v1/benchmarks",
        {
            "q": "SmellNet classification",
            "sort": "trending",
            "limit": 10,
            "offset": 0,
            "view": "compact",
        },
    )

    res_det = await tools.get_benchmark_results(
        "https://lacuna.tiptreesystems.com/benchmark/smellnet",
        task="instance-segmentation",
        split="test",
        role="proposed",
        limit=20,
    )
    assert res_det["kind"] == "benchmark"
    assert calls[1] == (
        "/api/v1/benchmarks/smellnet",
        {
            "task": "instance-segmentation",
            "split": "test",
            "role": "proposed",
            "sort": "score",
            "limit": 20,
            "offset": 0,
            "view": "compact",
            "include_quotes": False,
            "points_limit": 20,
            "points_offset": 0,
        },
    )

    with pytest.raises(ValueError, match="Invalid sort"):
        await tools.get_benchmark_results("smellnet", sort="alphabetical")


async def test_paper_blog_unavailable_returns_soft_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lacuna_research_mcp.errors import LacunaMCPError

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert path == "/api/v1/papers/art_noblog/blog"
        raise LacunaMCPError(
            "404",
            status_code=404,
            detail="No blog found for this paper",
        )

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    result = await tools.get_paper("art_noblog", view="blog")

    assert result["available"] is False
    assert result["artifact_id"] == "art_noblog"
    assert result["view"] == "blog"
    assert "No blog found for this paper" in result["message"]


async def test_paper_blog_missing_paper_404_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lacuna_research_mcp.errors import LacunaMCPError

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise LacunaMCPError("404", status_code=404, detail="Paper not found")

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    with pytest.raises(LacunaMCPError, match="404"):
        await tools.get_paper("art_missing", view="blog")


async def test_paper_title_string_returns_not_found_soft_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise AssertionError("api_payload should not be called for a title string")

    monkeypatch.setattr(tools, "api_payload", fail_api_payload)

    result = await tools.get_paper("LoLCATs: On Low-Rank Linearizing of Large Language Models")

    assert result["found"] is False
    assert "search_lacuna" in result["message"]


@pytest.mark.parametrize(
    ("raw_venue", "date_from", "date_to", "expected_venue", "expected_from", "expected_to"),
    [
        ("NeurIPS 2026 poster", None, None, "NeurIPS", "2026", "2026"),
        ("NeurIPS 2026 oral", None, None, "NeurIPS", "2026", "2026"),
        ("NeurIPS 2026", None, None, "NeurIPS", "2026", "2026"),
        ("Submitted to ICLR 2026", None, None, "ICLR", "2026", "2026"),
        ("ICLR 2027", "2025-01", None, "ICLR", "2025-01", None),
        ("NeurIPS", None, None, "NeurIPS", None, None),
        ("Artif. Intell. Law", "2023", None, "Artif. Intell. Law", "2023", None),
        ("b44b448f33c2", None, None, "b44b448f33c2", None, None),
    ],
)
async def test_search_normalizes_venue_filter(
    monkeypatch: pytest.MonkeyPatch,
    raw_venue: str,
    date_from: str | None,
    date_to: str | None,
    expected_venue: str,
    expected_from: str | None,
    expected_to: str | None,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert params is not None
        captured.update(params)
        return {"results": []}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna(
        "diffusion",
        search_type="paper",
        venue=raw_venue,
        date_from=date_from,
        date_to=date_to,
    )

    assert captured["venue"] == expected_venue
    assert captured.get("date_from") == expected_from
    assert captured.get("date_to") == expected_to


async def test_search_parses_json_encoded_resource_kind_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        assert params is not None
        captured.update(params)
        return {"results": []}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_lacuna(
        "photoplethysmography",
        search_type="resource",
        resource_kind='["dataset", "model"]',
    )

    assert captured["kind"] == ["dataset", "model"]


async def test_mcp_accepts_guessed_aliases_and_compact_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp import Client

    from lacuna_research_mcp import server

    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        return {"results": []}

    async def fake_api_object(path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        seen.append((path, params))
        return {"summary_markdown": "ok"}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)
    monkeypatch.setattr(tools, "api_object", fake_api_object)

    app = server.create_mcp()
    listed = {t.name: t for t in await app.list_tools()}
    assert "search_type" in listed["search_lacuna"].input_schema["properties"]
    assert "type_filter" not in listed["search_lacuna"].input_schema["properties"]
    assert "artifact_id_or_url" in listed["get_paper"].input_schema["properties"]
    assert "id_or_url" not in listed["get_paper"].input_schema["properties"]

    async with Client(app) as mcp_client:
        res_paper = await mcp_client.call_tool("get_paper", {"id_or_url": "art_alias123"})
        res_hyp = await mcp_client.call_tool(
            "get_hypothesis", {"hypothesis_id_or_url": "56aac27696aa3a26", "view": "compact"}
        )
        res_search = await mcp_client.call_tool(
            "search_lacuna", {"query": "SoftSMPL", "type_filter": "paper"}
        )

    assert not res_paper.is_error
    assert not res_hyp.is_error
    assert not res_search.is_error
    assert seen == [
        ("/api/v1/context/paper/art_alias123", {"view": "compact", "include_resources": True}),
        ("/api/v1/context/hypothesis/56aac27696aa3a26", {"view": "compact"}),
        (
            "/api/v1/search",
            {
                "q": "SoftSMPL",
                "type": "paper",
                "limit": 10,
                "offset": 0,
                "sort": "relevance",
                "ranking_profile": "default",
            },
        ),
    ]


async def test_paper_benchmarks_and_benchmark_aliases_and_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp import Client

    from lacuna_research_mcp import server

    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        if path == "/api/v1/search":
            return {"results": [{"id": "art_resolved", "matched_identifier": "arxiv"}]}
        return {"ok": True}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    async with Client(server.create_mcp()) as mcp_client:
        res_bmk = await mcp_client.call_tool(
            "get_benchmark_results",
            {"benchmark_id_or_slug": "uea", "query": "MiniRocket", "limit": 10},
        )
        res_pb_art = await mcp_client.call_tool(
            "get_paper_benchmarks", {"paper_or_work_id": "art_abc123"}
        )
        res_pb_wrk = await mcp_client.call_tool(
            "get_paper_benchmarks", {"artifact_id_or_url": "wrk_xyz789"}
        )
        res_pb_arxiv = await mcp_client.call_tool(
            "get_paper_benchmarks", {"artifact_id_or_url": "2611.01234"}
        )

    assert not res_bmk.is_error
    assert not res_pb_art.is_error
    assert not res_pb_wrk.is_error
    assert not res_pb_arxiv.is_error
    assert seen == [
        (
            "/api/v1/benchmarks/uea",
            {
                "sort": "score",
                "limit": 10,
                "offset": 0,
                "view": "compact",
                "include_quotes": False,
                "points_limit": 10,
                "points_offset": 0,
                "q": "MiniRocket",
            },
        ),
        ("/api/v1/papers/art_abc123/benchmarks", None),
        ("/api/v1/works/wrk_xyz789/benchmarks", None),
        ("/api/v1/search", {"q": "2611.01234", "type": "paper", "limit": 1}),
        ("/api/v1/papers/art_resolved/benchmarks", None),
    ]


async def test_conference_schedule_and_program_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lacuna_research_mcp.errors import LacunaMCPError

    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((path, params))
        if "/1999/" in path:
            raise LacunaMCPError("404", status_code=404, detail="No schedule found")
        return {"events": []}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    await tools.search_conference_schedule(
        venue="NeurIPS 2026",
        year=2026,
        query="diffusion",
        hub="Sydney",
        event_type="tutorial",
        session="Poster Session 1",
        limit=50,
        offset=100,
    )
    await tools.get_conference_program(venue="neurips", year=2026, hub="Atlanta", day="2026-12-08")
    miss_sched = await tools.search_conference_schedule(venue="neurips", year=1999)
    miss_prog = await tools.get_conference_program(venue="neurips", year=1999)

    assert miss_sched["found"] is False
    assert miss_prog["found"] is False
    assert seen[:2] == [
        (
            "/api/v1/venues/NeurIPS/2026/schedule",
            {
                "include_papers": True,
                "view": "search",
                "limit": 50,
                "offset": 100,
                "q": "diffusion",
                "hub": "Sydney",
                "event_type": "tutorial",
                "session": "Poster Session 1",
            },
        ),
        (
            "/api/v1/venues/neurips/2026/program",
            {"include_breaks": False, "hub": "Atlanta", "day": "2026-12-08"},
        ),
    ]


async def test_get_paper_fulltext_forwards_query_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_api_payload(
        path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        captured.append((path, params))
        return {"mode": "excerpts", "text": "matched passage", "fulltext_licensed": False}

    monkeypatch.setattr(tools, "api_payload", fake_api_payload)

    res = await tools.get_paper(
        "art_123",
        view="fulltext",
        query="  sliding window attention  ",
    )

    assert res["mode"] == "excerpts"
    assert captured == [
        ("/api/v1/papers/art_123/fulltext", {"offset": 0, "q": "sliding window attention"})
    ]
