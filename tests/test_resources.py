import httpx
import pytest
from mcp import Client

from lacuna_research_mcp import client, config, server, tools
from lacuna_research_mcp.errors import LacunaMCPError


@pytest.mark.parametrize("view", ["context", "full"])
@pytest.mark.parametrize("include", [None, True, False])
async def test_resources_forwarding(monkeypatch, view, include):
    calls = []

    async def api_payload(path, *, params):
        calls.append((path, params))
        payload = {"id": "art_test", "title": "Paper record"}
        if params["include_resources"]:
            payload["resources"] = [{"id": "art_code", "url": "https://github.com/example/code"}]
        return payload

    monkeypatch.setattr(tools, "api_payload", api_payload)
    kwargs = {} if include is None else {"include_resources": include}
    result = await tools.get_paper("art_test", view=view, **kwargs)
    assert len(calls) == 1
    expected_params = {"include_resources": True if include is None else include}
    if view == "context":
        expected_params["view"] = "compact"
        assert calls[0] == ("/api/v1/context/paper/art_test", expected_params)
    else:
        assert calls[0] == ("/api/v1/papers/art_test", expected_params)
    assert result["artifact_id"] == "art_test"
    if include is False:
        assert "resources" not in result
    else:
        assert result["resources"][0]["id"] == "art_code"
        assert result["resources"][0]["url"] == "https://github.com/example/code"


@pytest.mark.parametrize("view", ["preview", "blog", "figures", "concepts", "neighbors"])
async def test_isolated_views_unchanged(monkeypatch, view):
    async def api_payload(path, *, params):
        assert params is None
        return {}

    monkeypatch.setattr(tools, "api_payload", api_payload)
    await tools.get_paper("art_test", view=view)


@pytest.mark.parametrize("view", ["context", "full"])
async def test_mcp_resource_defaults_and_call(monkeypatch: pytest.MonkeyPatch, view: str) -> None:
    async def api_payload(path, *, params=None):
        if path in {"/api/v1/resources/art_code/context", "/api/v1/resources/art_code"}:
            return {"id": "art_code", "title": "Example code"}
        assert params["include_resources"] is True
        return {"resources": [{"id": "art_code", "url": "https://github.com/example/code"}]}

    monkeypatch.setattr(tools, "api_payload", api_payload)
    app = server.create_mcp()
    listed = {tool.name: tool for tool in await app.list_tools()}
    assert listed["get_paper"].input_schema["properties"]["include_resources"]["default"] is True
    async with Client(app) as client:
        result = await client.call_tool(
            "get_paper", {"artifact_id_or_url": "art_test", "view": view}
        )
        assert not result.is_error
        resource = result.structured_content["resources"][0]
        assert resource["id"] == "art_code"
        assert resource["url"].startswith("https://github.com/")
        detail = await client.call_tool("get_resource", {"resource_id_or_url": resource["id"]})
        assert not detail.is_error
        assert detail.structured_content["id"] == resource["id"]
        assert detail.structured_content["title"] == "Example code"


def _capture_search(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        return {"results": []}

    monkeypatch.setattr(tools, "api_payload", api_payload)
    return calls


def _fail_api(monkeypatch):
    async def api_payload(path, *, params=None):
        raise AssertionError("api_payload should not be called")

    monkeypatch.setattr(tools, "api_payload", api_payload)


@pytest.mark.parametrize("search_type", ["resource", "resources", " Resource "])
async def test_resource_search_type_aliases(monkeypatch, search_type):
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna("ImageNet", search_type=search_type)
    path, params = calls[0]
    assert path == "/api/v1/search"
    assert params["type"] == "resource"
    assert "kind" not in params
    assert "provider" not in params


@pytest.mark.parametrize(
    ("resource_kind", "expected"),
    [
        ("dataset", ["dataset"]),
        ("Datasets", ["Datasets"]),
        ("code", ["code"]),
        ("software,model", ["software,model"]),
        (["dataset", "model", "dataset"], ["dataset", "model", "dataset"]),
        (["demo"], ["demo"]),
    ],
)
async def test_resource_kind_forwarded_as_repeated_kind(monkeypatch, resource_kind, expected):
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna("ImageNet", search_type="resource", resource_kind=resource_kind)
    assert calls[0][1]["kind"] == expected


async def test_resource_provider_forwarded_and_allowed_with_all(monkeypatch):
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna(
        "ImageNet", search_type="all", resource_kind="dataset", provider=["HuggingFace", "zenodo"]
    )
    params = calls[0][1]
    assert params["type"] == "all"
    assert params["kind"] == ["dataset"]
    assert params["provider"] == ["HuggingFace", "zenodo"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"resource_kind": "datasets"}, "Invalid kind: 'datasets'."),
        ({"provider": "gitlab"}, "Invalid provider: 'gitlab'."),
        (
            {"search_type": "paper", "resource_kind": "dataset"},
            "kind/provider filters require type=resource or type=all.",
        ),
    ],
)
async def test_resource_filter_errors_come_from_server(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, message: str
) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, json={"error": message})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:

        async def get_http_client() -> httpx.AsyncClient:
            return http_client

        monkeypatch.setattr(client, "get_http_client", get_http_client)
        with pytest.raises(LacunaMCPError) as exc_info:
            await tools.search_lacuna("ImageNet", **kwargs)
    assert message in str(exc_info.value)
    assert len(requests) == 1
    if "resource_kind" in kwargs:
        assert requests[0].url.params.get_list("kind") == [kwargs["resource_kind"]]
    if "provider" in kwargs:
        assert requests[0].url.params.get_list("provider") == [kwargs["provider"]]


async def test_blank_resource_filters_do_not_restrict_all_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna(
        "ImageNet", resource_kind=[" "], provider="", date_from="2024", sort="year_desc"
    )
    assert calls[0][1]["date_from"] == "2024"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"search_type": "resource", "date_from": "2020"}, "date_from not supported"),
        (
            {"search_type": "all", "resource_kind": "dataset", "venue": "icml"},
            "venue not supported",
        ),
        ({"search_type": "resource", "sort": "year_desc"}, "not supported for resource search"),
        ({"search_type": "paper", "sort": "popular"}, "only supported for resource search"),
        ({"search_type": "all", "sort": "linked"}, "only supported for resource search"),
    ],
)
async def test_resource_search_rejects_unsupported_combinations(monkeypatch, kwargs, message):
    _fail_api(monkeypatch)
    with pytest.raises(ValueError, match=message):
        await tools.search_lacuna("ImageNet", **kwargs)


async def test_resource_search_accepts_resource_fields_and_bm25(monkeypatch):
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna(
        "image classification benchmark",
        search_type="resource",
        resource_kind="dataset",
        ranking_profile="bm25",
        fields="title^2,description,topics,paper_titles,provider_key",
    )
    params = calls[0][1]
    assert params["ranking_profile"] == "bm25_title_abstract"
    assert params["fields"] == "title^2,description,topics,paper_titles,provider_key"


@pytest.mark.parametrize("resource_sort", ("popular", "linked", "updated"))
async def test_resource_search_accepts_popularity_and_link_sorts(monkeypatch, resource_sort):
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna(
        "math reasoning",
        search_type="resource",
        resource_kind="dataset",
        provider="huggingface",
        sort=resource_sort,
    )
    assert calls[0][1]["sort"] == resource_sort


@pytest.mark.parametrize(
    "value",
    [
        "art_072e",
        "/resource/penfever-janus-dataset/art_072e",
        "https://lacuna.tiptreesystems.com/resource/penfever-janus-dataset/art_072e?tab=papers",
    ],
)
async def test_get_resource_accepts_id_or_url(monkeypatch, value):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        return {"id": "art_072e", "kind": "dataset"}

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource(value)
    assert calls == [("/api/v1/resources/art_072e/context", None)]
    assert result["resource_id"] == "art_072e"


async def test_resource_search_accepts_semantic_ranking_profile(monkeypatch):
    calls = _capture_search(monkeypatch)
    await tools.search_lacuna(
        "blackwell tcgen05 cute gemm",
        search_type="resource",
        ranking_profile="semantic",
        limit=3,
    )
    assert calls[0][0] == "/api/v1/search"
    assert calls[0][1]["type"] == "resource"
    assert calls[0][1]["ranking_profile"] == "semantic"


async def test_get_resource_views_and_validation(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        return {"id": "art_cutlass", "ok": True}

    monkeypatch.setattr(tools, "api_payload", api_payload)

    await tools.get_resource("art_cutlass", view="context", query="tcgen05", limit=5)
    await tools.get_resource("art_cutlass", view="readme", offset=100, max_chars=5000)
    await tools.get_resource("art_cutlass", view="tree", path="include/cute", query="sm100")
    await tools.get_resource("art_cutlass", view="search", query="TiledMMA", path="include")
    await tools.get_resource(
        "art_cutlass",
        view="file",
        path="include/cute/atom/mma_traits_sm100.hpp",
        offset=0,
        max_chars=4000,
    )
    await tools.get_resource("art_cutlass", view="full")

    assert calls == [
        ("/api/v1/resources/art_cutlass/context", {"q": "tcgen05", "limit": 5}),
        ("/api/v1/resources/art_cutlass/readme", {"offset": 100, "max_chars": 5000}),
        (
            "/api/v1/resources/art_cutlass/tree",
            {"limit": 10, "offset": 0, "path": "include/cute", "q": "sm100"},
        ),
        (
            "/api/v1/resources/art_cutlass/search",
            {"q": "TiledMMA", "limit": 10, "offset": 0, "path": "include"},
        ),
        (
            "/api/v1/resources/art_cutlass/file",
            {"path": "include/cute/atom/mma_traits_sm100.hpp", "offset": 0, "max_chars": 4000},
        ),
        ("/api/v1/resources/art_cutlass", None),
    ]

    empty_search = await tools.get_resource("art_cutlass", view="search")
    assert empty_search["fallback_from_view"] == "search"
    assert "view='tree'" in empty_search["note"]
    assert calls[-1] == ("/api/v1/resources/art_cutlass/tree", {"limit": 10, "offset": 0})

    with pytest.raises(ValueError, match="path is required"):
        await tools.get_resource("art_cutlass", view="file")


async def test_get_resource_context_falls_back_when_route_missing(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append(path)
        if path.endswith("/context"):
            raise LacunaMCPError("Not Found", status_code=404, detail="Not Found")
        return {"id": "art_legacy", "title": "Legacy"}

    monkeypatch.setattr(tools, "api_payload", api_payload)
    res = await tools.get_resource("art_legacy", view="context")
    assert res["resource_id"] == "art_legacy"
    assert calls == ["/api/v1/resources/art_legacy/context", "/api/v1/resources/art_legacy"]


async def test_mcp_resource_search_over_http(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "query": "ImageNet",
                "type_filter": "resource",
                "total_results": 1,
                "results": [
                    {
                        "type": "resource",
                        "id": "art_072e",
                        "kind": "dataset",
                        "provider": "huggingface",
                        "linked_paper_count": 1,
                        "context_url": "/resource/penfever-janus-dataset/art_072e",
                        "url": "https://huggingface.co/datasets/penfever/JANuS_dataset",
                        "description": "See [paper](/paper/robust/art_9c0c).",
                    }
                ],
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def get_http_client():
        return http_client

    monkeypatch.setattr(client, "get_http_client", get_http_client)
    app = server.create_mcp()
    listed = {tool.name: tool for tool in await app.list_tools()}
    properties = listed["search_lacuna"].input_schema["properties"]
    assert "resource_kind" in properties
    assert "provider" in properties
    assert 'resource_kind="dataset"' in listed["search_lacuna"].description
    assert "get_resource" in listed
    async with Client(app) as mcp_client:
        result = await mcp_client.call_tool(
            "search_lacuna",
            {
                "query": "ImageNet",
                "search_type": "resource",
                "resource_kind": ["dataset", "model"],
                "provider": "huggingface",
            },
        )
    await http_client.aclose()

    assert not result.is_error
    assert len(requests) == 1
    query = requests[0].url.params
    assert requests[0].url.path == "/api/v1/search"
    assert query["type"] == "resource"
    assert query.get_list("kind") == ["dataset", "model"]
    assert query.get_list("provider") == ["huggingface"]
    item = result.structured_content["results"][0]
    assert item["context_url"] == (
        f"{config.DEFAULT_SITE_URL}/resource/penfever-janus-dataset/art_072e"
    )
    assert item["url"] == (f"{config.DEFAULT_SITE_URL}/resource/penfever-janus-dataset/art_072e")
    assert item["external_url"] == "https://huggingface.co/datasets/penfever/JANuS_dataset"
    assert item["on_lacuna"]["ask_url"] == (
        f"{config.DEFAULT_SITE_URL}/resource/penfever-janus-dataset/art_072e?ask=1"
    )
    assert f"{config.DEFAULT_SITE_URL}/paper/robust/art_9c0c" in item["description"]


@pytest.mark.parametrize(
    "value",
    [
        "https://example.com/microsoft/LoRA",
        "/resource/microsoft-lora",
        "art_bad/path",
        "art_",
        "",
    ],
)
async def test_invalid_resource_inputs_give_recovery_without_request(monkeypatch, value):
    _fail_api(monkeypatch)
    async with Client(server.create_mcp()) as mcp_client:
        result = await mcp_client.call_tool("get_resource", {"resource_id_or_url": value})
    assert result.is_error
    message = " ".join(item.text for item in result.content if item.type == "text")
    assert "Expected a resource ID (art_...)" in message
    assert "/resource/<slug>/art_..." in message
    assert 'search_type="resource"' in message
    assert "context_url" in message


@pytest.mark.parametrize(
    ("raw_input", "expected_ref"),
    [
        ("nvidia/OpenMathReasoning", "nvidia/OpenMathReasoning"),
        ("dataset:nvidia/OpenMathReasoning", "dataset:nvidia/OpenMathReasoning"),
        (
            "https://huggingface.co/datasets/nvidia/OpenMathReasoning/tree/main",
            "https://huggingface.co/datasets/nvidia/OpenMathReasoning",
        ),
        (
            "https://github.com/linkedin/Liger-Kernel.git",
            "https://github.com/linkedin/Liger-Kernel",
        ),
    ],
)
async def test_get_resource_resolves_external_slug_and_url(monkeypatch, raw_input, expected_ref):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        if path == "/api/v1/resources/resolve":
            assert params == {"ref": expected_ref, "id_only": "true"}
            return {"id": "art_resolved", "resource_id": "art_resolved"}
        assert path == "/api/v1/resources/art_resolved/context"
        return {"id": "art_resolved", "title": "resolved-resource"}

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource(raw_input)
    assert result["resource_id"] == "art_resolved"
    assert len(calls) == 2


async def test_get_resource_full_view_resolves_without_id_only(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        assert path == "/api/v1/resources/resolve"
        assert params == {"ref": "nvidia/OpenMathReasoning"}
        return {
            "id": "art_resolved",
            "title": "nvidia/OpenMathReasoning",
            "content_text": "x" * 200,
        }

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource("nvidia/OpenMathReasoning", view="full", max_chars=80)
    assert result["resource_id"] == "art_resolved"
    assert len(result["content_text"]) == 80
    assert result["truncated"] is True
    assert len(calls) == 1


async def test_get_resource_external_ref_falls_back_to_resource_search(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        if path == "/api/v1/resources/resolve":
            raise LacunaMCPError("Not found", status_code=404)
        if path == "/api/v1/resources":
            return {
                "items": [
                    {
                        "id": "art_ds_1",
                        "kind": "dataset",
                        "provider": "huggingface",
                        "provider_key": "dataset:open-thoughts/openthoughts3-1.2m",
                        "title": "open-thoughts/OpenThoughts3-1.2M",
                        "url": "https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M",
                    }
                ]
            }
        if path == "/api/v1/resources/art_ds_1/context":
            return {"id": "art_ds_1", "title": "open-thoughts/OpenThoughts3-1.2M"}
        raise AssertionError(f"Unexpected path {path}")

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource(
        "https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M"
    )
    assert result["resource_id"] == "art_ds_1"
    assert [c[0] for c in calls] == [
        "/api/v1/resources/resolve",
        "/api/v1/resources",
        "/api/v1/resources/art_ds_1/context",
    ]


async def test_benchmark_resource_filters_scale_and_tool_assisted(monkeypatch):
    async def api_payload(path, *, params=None):
        return {
            "benchmark": {"id": "bmk_aime25", "name": "AIME 2025", "paper_count": 2},
            "cohorts": [
                {
                    "task": "math",
                    "metric_key": "accuracy",
                    "higher_is_better": True,
                    "split": "test",
                    "points": [
                        {
                            "method": "K2-Horizon-7B + Magenta",
                            "title": "Closing the Loop with Lean Verification",
                            "value": 100.0,
                        },
                        {
                            "method": "DeepSeek-R1-671B",
                            "title": "DeepSeek-R1",
                            "value": 79.8,
                        },
                        {
                            "method": "Qwen3-4B",
                            "title": "Qwen3 Technical Report",
                            "value": 53.3,
                        },
                    ],
                }
            ],
            "observations": {"items": []},
        }

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource(
        "aime-2025",
        max_params_b=8.0,
        exclude_tool_assisted=True,
    )
    scores = result["leaderboards"][0]["scores"]
    assert len(scores) == 1
    assert scores[0]["method"] == "Qwen3-4B"
    assert scores[0]["inferred_params_b"] == 4.0


@pytest.mark.parametrize("status", [404, 403])
async def test_resource_http_errors_give_hint_only_for_not_found(monkeypatch, status):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, text="<!DOCTYPE html><title>Not found</title>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:

        async def get_http_client():
            return http_client

        monkeypatch.setattr(client, "get_http_client", get_http_client)
        async with Client(server.create_mcp()) as mcp_client:
            result = await mcp_client.call_tool("get_resource", {"resource_id_or_url": "art_paper"})
    assert len(requests) == 1
    assert result.is_error
    message = " ".join(item.text for item in result.content if item.type == "text")
    if status == 404:
        assert "Resource 'art_paper' was not found" in message
        assert "If this is a paper ID, use get_paper" in message
        assert "context_url" in message
        assert "<!DOCTYPE" not in message
    else:
        assert "403" in message
        assert "get_paper" not in message


async def test_get_resource_full_view_forwards_and_clips_max_chars(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        return {
            "id": "art_cutlass",
            "title": "NVIDIA/cutlass",
            "content_text": "x" * 200,
            "readme": "y" * 150,
        }

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource("art_cutlass", view="full", max_chars=50)
    assert calls == [("/api/v1/resources/art_cutlass", {"max_chars": 50})]
    assert len(result["content_text"]) == 50
    assert len(result["readme"]) == 50
    assert result["truncated"] is True
    assert result["max_chars"] == 50


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: LacunaMCPError(
            "No fulltext", status_code=404, reason="fulltext_unavailable", detail="No fulltext"
        ),
        lambda: LacunaMCPError("Gateway Timeout", status_code=504, detail="Upstream timed out"),
        lambda: LacunaMCPError("Lacuna API request failed: ReadTimeout", status_code=None),
    ],
)
async def test_get_paper_fulltext_graceful_fallback_returns_context(monkeypatch, exc_factory):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        if path.endswith("/fulltext"):
            raise exc_factory()
        if path.endswith("/context/paper/art_p1"):
            return {
                "artifact_id": "art_p1",
                "title": "Test Paper",
                "abstract": "Compact abstract.",
                "summary_markdown": "## Summary",
                "year": 2026,
            }
        raise AssertionError(f"Unexpected path {path}")

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_paper("art_p1", view="fulltext")
    assert result["available"] is False
    assert result["fulltext_available"] is False
    assert result["artifact_id"] == "art_p1"
    assert result["title"] == "Test Paper"
    assert result["abstract"] == "Compact abstract."
    assert result["summary_markdown"] == "## Summary"
    assert calls[0][0] == "/api/v1/papers/art_p1/fulltext"
    assert calls[1][0] == "/api/v1/context/paper/art_p1"


async def test_get_paper_context_front_loads_implementations_dedups_and_caps_versions(monkeypatch):
    async def api_payload(path, *, params=None):
        assert path == "/api/v1/context/paper/art_qlora"
        return {
            "id": "art_qlora",
            "title": "QLoRA",
            "summary_markdown": "## Long summary\n" + ("x" * 2000),
            "authors": [{"name": "Tim Dettmers"}],
            "resources": [
                {
                    "id": "art_gh_qlora",
                    "kind": "codebase",
                    "url": "https://github.com/artidoro/qlora",
                },
                {
                    "id": "art_ds_oasst",
                    "kind": "dataset",
                    "url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
                },
            ],
            "implementations": {
                "official_code": [
                    {
                        "id": "art_gh_qlora",
                        "title": "artidoro/qlora",
                        "url": "https://github.com/artidoro/qlora",
                    }
                ],
                "library_implementations": [
                    {
                        "repo": "huggingface/peft",
                        "path": "src/peft/tuners/lora/bnb.py",
                        "symbol": "Linear4bit",
                        "start_line": 42,
                    }
                ],
            },
            "versions": [
                {"id": f"art_v{i}", "year": 2023 + i, "empty": "", "none_field": None}
                for i in range(8)
            ],
        }

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_paper("art_qlora", view="context")
    keys = list(result.keys())
    assert keys.index("implementations") < keys.index("summary_markdown")
    assert keys.index("resources") < keys.index("summary_markdown")
    assert [r["id"] for r in result["resources"]] == ["art_ds_oasst"]
    assert len(result["versions"]) == 5
    assert result["versions_total"] == 8
    assert result["versions_truncated"] is True
    assert "empty" not in result["versions"][0]
    assert "none_field" not in result["versions"][0]


async def test_benchmark_resource_forwards_scale_code_weights_and_compacts_rows(monkeypatch):
    calls = []

    async def api_payload(path, *, params=None):
        calls.append((path, params))
        long_quote = "Q" * 320
        return {
            "benchmark": {"id": "bmk_gpqa", "name": "GPQA-Diamond", "paper_count": 50},
            "cohorts": [
                {
                    "task": "qa",
                    "metric_key": "accuracy",
                    "higher_is_better": True,
                    "split": "test",
                    "points": [
                        {
                            "paper": "art_p1",
                            "paper_id": "art_p1",
                            "date": "2026-01-01",
                            "published_date": "2026-01-01",
                            "method": "FlyBy-8B (Llama-3.1-8B vs 70B)",
                            "params_b": 8.0,
                            "has_code": True,
                            "has_weights": True,
                            "provenance": "measured",
                            "value": 61.5,
                            "evidence": {"source_quote": long_quote, "provenance": "measured"},
                        },
                        {
                            "paper_id": "art_p2",
                            "method": "ClosedModel-4B",
                            "params_b": 4.0,
                            "has_code": False,
                            "has_weights": True,
                            "value": 70.0,
                        },
                        {
                            "paper_id": "art_p3",
                            "method": "CodeOnly-4B",
                            "params_b": 4.0,
                            "has_code": True,
                            "has_weights": False,
                            "value": 68.0,
                        },
                    ],
                }
            ]
            + [
                {
                    "task": f"t{i}",
                    "metric_key": "accuracy",
                    "points": [{"value": 1.0}],
                }
                for i in range(25)
            ],
            "observations": {
                "total": 1,
                "items": [
                    {
                        "id": "obs_1",
                        "work_id": "wrk_1",
                        "paper_id": "art_p1",
                        "claim_index": 0,
                        "is_paper_local": False,
                        "metric": "acc",
                        "metric_label": "Accuracy",
                        "task": "qa",
                        "task_label": "QA",
                        "value": 61.5,
                        "numeric_value": 61.5,
                        "method": "FlyBy-8B (Llama-3.1-8B vs 70B)",
                        "params_b": 8.0,
                        "has_code": True,
                        "has_weights": True,
                        "provenance": "measured",
                        "evidence": {"source_quote": long_quote, "provenance": "measured"},
                        "compute": {
                            "label": "8x H100",
                            "hardware": "H100",
                            "quote": "Trained on 8x H100 for 48 hours...",
                        },
                    }
                ],
            },
        }

    monkeypatch.setattr(tools, "api_payload", api_payload)
    result = await tools.get_resource(
        "gpqa-diamond",
        max_params_b=8.0,
        has_code=True,
        has_weights=True,
    )
    assert calls[0][0] == "/api/v1/benchmarks/gpqa-diamond"
    assert calls[0][1]["max_params_b"] == 8.0
    assert calls[0][1]["has_code"] is True
    assert calls[0][1]["has_weights"] is True

    scores = result["leaderboards"][0]["scores"]
    assert [s["paper_id"] for s in scores] == ["art_p1"]
    assert scores[0]["inferred_params_b"] == 8.0
    assert "paper" not in scores[0]
    assert "date" not in scores[0]
    assert len(scores[0]["evidence"]["source_quote"]) <= 202
    assert "provenance" not in scores[0]["evidence"]

    obs = result["scores"]["items"]
    assert len(obs) == 1
    assert "quote" not in obs[0]["compute"]
    assert obs[0]["compute"]["hardware"] == "H100"
    assert "claim_index" not in obs[0]
    assert "work_id" not in obs[0]
    assert len(result["other_leaderboards"]) == 15
    assert result["other_leaderboards_total"] == 23
