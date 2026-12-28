from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import AliasChoices, BeforeValidator, Field

from lacuna_research_mcp.client import RUNTIME, api_object, api_payload, api_post
from lacuna_research_mcp.config import (
    AUTHOR_COLLECTION_MAX_LIMIT,
    DEFAULT_AUTHOR_LIST_LIMIT,
    DEFAULT_AUTHOR_NEIGHBORS_LIMIT,
    DIRECTION_PAPERS_MAX_LIMIT,
    INSTITUTION_AUTHORS_MAX_LIMIT,
    SEARCH_MAX_LIMIT,
)
from lacuna_research_mcp.errors import RESOURCE_LOOKUP_HINT, LacunaMCPError
from lacuna_research_mcp.ids import (
    external_paper_identifier,
    extract_benchmark_identifier,
    extract_cluster_id,
    extract_external_resource_ref,
    extract_hypothesis_id,
    extract_paper_id,
    extract_resource_id,
    extract_route_key,
    extract_venue_key_year,
    extract_work_page_id,
    is_benchmark_reference,
    is_web_url,
    path_segment,
)
from lacuna_research_mcp.normalize import make_absolute_lacuna_url

_WORK_INTERNAL_FIELDS = frozenset(
    {
        "work_id",
        "work_url",
        "identity_anchor_artifact_id",
        "matched_artifact_id",
    }
)
_OMIT_WHEN_EMPTY = frozenset({"resources", "versions", "benchmarks"})

_SEARCH_TYPE_ALIASES = {
    "all": "all",
    "cluster": "cluster",
    "clusters": "cluster",
    "direction": "cluster",
    "directions": "cluster",
    "paper": "paper",
    "papers": "paper",
    "work": "paper",
    "works": "paper",
    "author": "author",
    "authors": "author",
    "institution": "institution",
    "institutions": "institution",
    "venue": "venue",
    "venues": "venue",
    "hypothesis": "hypothesis",
    "hypotheses": "hypothesis",
    "proposal": "hypothesis",
    "proposals": "hypothesis",
    "resource": "resource",
    "resources": "resource",
    "benchmark": "benchmark",
    "benchmarks": "benchmark",
}

_SEARCH_RANKING_PROFILES = {
    "default": "default",
    "lexical": "default",
    "bm25": "bm25_title_abstract",
    "bm25_title_abstract": "bm25_title_abstract",
    "semantic": "semantic",
}

# Elasticsearch documents for these types lack the fields the profile ranks on,
# so that search leg cannot match them; the server would then fall back to
# substring search and ignore the requested profile. "all" includes papers, so
# it is never rejected.
_RANKING_PROFILE_UNSUPPORTED_TYPES: dict[str, tuple[frozenset[str], str]] = {
    "bm25_title_abstract": (
        frozenset({"author", "institution", "benchmark"}),
        "author, institution, and benchmark records have no paper title or abstract fields",
    ),
    "semantic": (
        frozenset({"author", "institution", "cluster", "hypothesis", "venue", "benchmark"}),
        "only papers and resources have semantic embeddings",
    ),
}

_PAPER_SEARCH_SORTS = frozenset({"relevance", "year_desc", "year_asc"})
_RESOURCE_SEARCH_SORTS = frozenset({"relevance", "popular", "linked", "updated"})
_SEARCH_SORTS = _PAPER_SEARCH_SORTS | _RESOURCE_SEARCH_SORTS

# Text fields the server's lexical ranker accepts, mapped to the search types
# whose documents actually carry that field (per the server's search indexer).
# The server silently drops unknown field
# names, silently caps weights above 100, and — when a requested field is
# absent from the target type's documents — returns nothing on that leg and
# falls back to substring/title matching, ignoring the requested fields. All of
# these are validated here instead so the caller gets an error rather than a
# silently degraded ranking.
# Resource documents copy their description, topics, README text, and linked
# paper/author/direction text into "title", so "title" searches all of it.
_SEARCH_FIELD_TYPES: dict[str, frozenset[str]] = {
    "title": frozenset({"paper", "cluster", "venue", "hypothesis", "resource"}),
    "abstract": frozenset({"paper"}),
    "summary": frozenset({"paper"}),
    "concepts": frozenset({"paper"}),
    "name": frozenset({"author", "institution", "venue"}),
    "top_names": frozenset({"cluster", "hypothesis"}),
    "venue": frozenset({"paper", "venue"}),
    "description": frozenset({"resource"}),
    "topics": frozenset({"resource"}),
    "provider_key": frozenset({"resource"}),
    "paper_titles": frozenset({"resource"}),
}
_SEARCH_FIELDS = frozenset(_SEARCH_FIELD_TYPES)
_SEARCH_FIELD_MAX_WEIGHT = 100.0


def _normalize_search_type(search_type: str | None) -> str:
    value = "" if search_type is None else str(search_type).strip().lower()
    if not value:
        return "all"
    if value in _SEARCH_TYPE_ALIASES:
        return _SEARCH_TYPE_ALIASES[value]
    valid_values = ", ".join(sorted(_SEARCH_TYPE_ALIASES))
    raise ValueError(f"Invalid search_type {search_type!r}. Valid values: {valid_values}")


def _normalize_ranking_profile(ranking_profile: str | None, search_type: str) -> str:
    value = "" if ranking_profile is None else str(ranking_profile).strip().lower()
    if not value:
        return "default"
    if value in _SEARCH_RANKING_PROFILES:
        normalized = _SEARCH_RANKING_PROFILES[value]
        unsupported_types, reason = _RANKING_PROFILE_UNSUPPORTED_TYPES.get(
            normalized, (frozenset(), "")
        )
        if search_type in unsupported_types:
            raise ValueError(
                f"ranking_profile {ranking_profile!r} is not supported for "
                f"search_type {search_type!r} ({reason}); the server would fall "
                "back to substring search and silently ignore the requested "
                "ranking profile. Use the default profile instead."
            )
        return normalized
    valid_values = ", ".join(sorted(_SEARCH_RANKING_PROFILES))
    raise ValueError(f"Invalid ranking_profile {ranking_profile!r}. Valid values: {valid_values}")


_SORT_ALIASES: dict[str, str] = {
    "date": "year_desc",
    "newest": "year_desc",
    "recent": "year_desc",
    "published_date": "year_desc",
    "date_desc": "year_desc",
    "oldest": "year_asc",
    "date_asc": "year_asc",
    "default": "relevance",
    "best": "relevance",
    "score": "relevance",
}


def _normalize_sort(sort: str | None) -> str:
    value = "" if sort is None else str(sort).strip().lower()
    if not value:
        return "relevance"
    value = _SORT_ALIASES.get(value, value)
    if value in _SEARCH_SORTS:
        return value
    valid_values = ", ".join(sorted(_SEARCH_SORTS))
    raise ValueError(f"Invalid sort {sort!r}. Valid values: {valid_values}")


def _normalize_fields(fields: str | None, search_type: str) -> str | None:
    value = "" if fields is None else str(fields).strip()
    if not value:
        return None
    parts: list[str] = []
    seen_fields: set[str] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        field, sep, weight_raw = part.rpartition("^")
        if not sep:
            field, weight_raw = weight_raw, ""
        field = field.strip().lower()
        if field == "names":
            field = "name"
        elif field == "titles":
            field = "title"
        if sep:
            weight_raw = weight_raw.strip()
            try:
                weight = float(weight_raw)
            except ValueError:
                weight = math.nan
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"Invalid fields entry {part!r}: weight must be a finite "
                    "positive number; the server would silently fall back to a "
                    "default weight."
                )
            if weight > _SEARCH_FIELD_MAX_WEIGHT:
                raise ValueError(
                    f"Invalid fields entry {part!r}: weight must be <= "
                    f"{_SEARCH_FIELD_MAX_WEIGHT:g}; the server would silently cap it."
                )
        supported_types = _SEARCH_FIELD_TYPES.get(field)
        if supported_types is None:
            # Drop unknown field names rather than hard-failing when callers guess.
            continue
        if search_type != "all" and search_type not in supported_types:
            # Map natural cross-type aliases (name <-> title) instead of rejecting.
            if field == "name" and search_type in _SEARCH_FIELD_TYPES["title"]:
                field = "title"
            elif field == "title" and search_type in _SEARCH_FIELD_TYPES["name"]:
                field = "name"
            else:
                continue
        if field in seen_fields:
            continue
        seen_fields.add(field)
        parts.append(f"{field}^{weight_raw}" if sep else field)
    if not parts:
        # All requested fields were cross-type/unapplicable; fall back to default fields.
        return None
    return ",".join(parts)


_PAPER_VIEW_ROUTES: dict[str, str] = {
    "context": "/api/v1/context/paper/{artifact_id}",
    "full": "/api/v1/papers/{artifact_id}",
    "preview": "/api/v1/papers/{artifact_id}/preview",
    "blog": "/api/v1/papers/{artifact_id}/blog",
    "figures": "/api/v1/papers/{artifact_id}/figures",
    "concepts": "/api/v1/papers/{artifact_id}/concepts",
    "neighbors": "/api/v1/papers/{artifact_id}/neighbors",
    "fulltext": "/api/v1/papers/{artifact_id}/fulltext",
    "benchmarks": "/api/v1/papers/{artifact_id}/benchmarks",
}

_DIRECTION_VIEW_ROUTES: dict[str, str] = {
    "context": "/api/v1/context/direction/{cluster_id}",
    "full": "/api/v1/clusters/{cluster_id}",
}

_RESOURCE_VIEW_ROUTES: dict[str, str] = {
    "context": "/api/v1/resources/{resource_id}/context",
    "overview": "/api/v1/resources/{resource_id}/context",
    "symbols": "/api/v1/resources/{resource_id}/symbols",
    "config": "/api/v1/resources/{resource_id}/config",
    "readme": "/api/v1/resources/{resource_id}/readme",
    "tree": "/api/v1/resources/{resource_id}/tree",
    "search": "/api/v1/resources/{resource_id}/search",
    "file": "/api/v1/resources/{resource_id}/file",
    "full": "/api/v1/resources/{resource_id}",
}

# Context tools whose server `context` route accepts a compact/complete `view`
# query param. The MCP-facing value "context" maps to the server's compact shape;
# "full" maps to the server's complete shape on the same route.
_HYPOTHESIS_VIEW_ROUTES: dict[str, str] = {"context": "compact", "full": "complete"}
_CONTEXT_VIEW_ROUTES: dict[str, str] = {"context": "compact", "full": "complete"}
_AUTHOR_CONTEXT_VIEW_ROUTES: dict[str, str] = {
    "context": "compact",
    "profile": "profile",
    "full": "complete",
}
# Direction papers is a list route (not a context envelope), so its values map
# straight through to the server `view` query param.
_DIRECTION_PAPERS_VIEW_ROUTES: dict[str, str] = {"compact": "compact", "full": "complete"}


def _normalize_view(view: str, routes: dict[str, str]) -> str:
    if view == "compact" and "context" in routes and "compact" not in routes:
        return "context"
    if view in routes:
        return view
    valid_values = ", ".join(routes)
    raise ValueError(f"Invalid view {view!r}. Valid values: {valid_values}")


def _alias_compact_view(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() == "compact":
        return "context"
    return value


_CompactAsContext = BeforeValidator(_alias_compact_view)


def _alias_paper_view(value: Any) -> Any:
    # The default view is the one that carries a paper's summary.
    if isinstance(value, str) and value.strip().lower() == "summary":
        return "context"
    return _alias_compact_view(value)


PaperView = Annotated[
    Literal[
        "context",
        "full",
        "preview",
        "blog",
        "figures",
        "concepts",
        "neighbors",
        "fulltext",
        "benchmarks",
    ],
    BeforeValidator(_alias_paper_view),
]
DirectionView = Annotated[Literal["context", "full"], _CompactAsContext]
ResourceView = Annotated[
    Literal[
        "context",
        "overview",
        "scores",
        "baseline",
        "symbols",
        "config",
        "readme",
        "tree",
        "search",
        "file",
        "full",
    ],
    _CompactAsContext,
]
HypothesisView = Annotated[Literal["context", "full"], _CompactAsContext]
ContextView = Annotated[Literal["context", "full"], _CompactAsContext]
AuthorContextView = Annotated[Literal["context", "profile", "full"], _CompactAsContext]
DirectionPapersView = Literal["compact", "full"]


def _named(canonical: str, *also: str) -> Any:
    """Accept the other names callers use for an identifier argument.

    The published schema lists only the canonical name. Models often guess a
    shorter one (paper_id, hypothesis_id, author, id_or_url), and nothing is
    gained by refusing a call whose meaning is clear.
    """
    return Field(validation_alias=AliasChoices(canonical, *also, "id_or_url", "id", "url"))


SearchTypeParam = Annotated[
    str,
    Field(validation_alias=AliasChoices("search_type", "type_filter", "type")),
]


PaperRef = Annotated[
    str,
    _named(
        "artifact_id_or_url",
        "paper_id_or_url",
        "paper_or_work_id",
        "paper_id",
        "paper_url",
        "paper",
        "artifact_id",
        "arxiv_id",
        "doi",
    ),
]
HypothesisRef = Annotated[
    str, _named("hypothesis_id_or_url", "hypothesis_id", "hypothesis_url", "hypothesis")
]
DirectionRef = Annotated[
    str | int,
    _named(
        "cluster_id_or_url",
        "direction_id_or_url",
        "direction_id",
        "direction_url",
        "direction",
        "cluster_id",
        "cluster_url",
        "cluster",
    ),
]
ResourceRef = Annotated[
    str,
    _named(
        "resource_id_or_url",
        "resource_id",
        "resource_url",
        "resource",
        "benchmark_id_or_url",
        "benchmark",
        "slug",
    ),
]
_AUTHOR_NAMES = ("author_id_or_url", "author_id", "author_url", "author_name", "author")
AuthorRef = Annotated[str, _named(*_AUTHOR_NAMES)]
AuthorFilterRef = Annotated[str | None, Field(validation_alias=AliasChoices(*_AUTHOR_NAMES))]
VenueRef = Annotated[
    str,
    _named(
        "venue_key_or_url",
        "venue_id_or_url",
        "venue_key",
        "venue_id",
        "venue_url",
        "venue_name",
        "venue",
    ),
]
InstitutionRef = Annotated[
    str,
    _named(
        "institution_key_or_url",
        "institution_id_or_url",
        "institution_key",
        "institution_id",
        "institution_url",
        "institution_name",
        "institution",
    ),
]
BenchmarkRef = Annotated[
    str,
    _named(
        "benchmark_id_or_url",
        "benchmark_id_or_slug",
        "benchmark",
        "benchmark_id",
        "benchmark_slug",
        "benchmark_url",
        "slug",
    ),
]


_VENUE_PREFIX_RE = re.compile(
    r"^(?:submitted\s+to|accepted\s+(?:to|at)|published\s+(?:in|at))\s+",
    re.IGNORECASE,
)
_VENUE_YEAR_TRACK_RE = re.compile(
    r"^(?P<venue>.+?)\s+(?P<year>(?:19|20)\d{2})(?:\s+(?:poster|oral|spotlight|findings|main|track|demo|workshop|datasets\s+and\s+benchmarks))?$",
    re.IGNORECASE,
)


def _normalize_venue_filter(
    venue: str | None,
    date_from: str | None,
    date_to: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Strip common submission prefixes and trailing year/track labels from venue filters.

    The search API matches `venue` against the bare conference acronym or venue key
    (e.g. "NeurIPS", "ICLR") and filters years via `date_from`/`date_to`. Callers
    frequently pass strings like "NeurIPS 2026 poster" or "Submitted to ICLR 2026",
    which otherwise return zero results.
    """
    if venue is None:
        return None, date_from, date_to
    cleaned = venue.strip()
    if not cleaned:
        return None, date_from, date_to
    cleaned = _VENUE_PREFIX_RE.sub("", cleaned).strip()
    match = _VENUE_YEAR_TRACK_RE.match(cleaned)
    if match:
        cleaned = match.group("venue").strip()
        year = match.group("year")
        if date_from is None and date_to is None:
            date_from = year
            date_to = year
    return cleaned or None, date_from, date_to


def _normalize_str_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
                return parsed
        return [value]
    return list(value)


_BENCHMARK_SEARCH_SORTS = {"relevance": "papers", "popular": "papers", "trending": "trending"}


async def _filtered_benchmark_search(
    query: str,
    *,
    filters: dict[str, str],
    reproducible_only: bool,
    sort: str,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    """Search benchmarks with filters the general search route does not take."""
    params: dict[str, Any] = {"sort": sort, "limit": limit, "offset": offset, **filters}
    if query.strip():
        params["q"] = query.strip()
    if reproducible_only:
        params["reproducible_only"] = True
    listing = await api_payload("/api/v1/benchmarks", params=params)
    results = [
        {
            "type": "benchmark",
            "id": item.get("id"),
            "title": item.get("name"),
            "url": item.get("url"),
            "n_papers": item.get("paper_count"),
            "n_recent_papers": item.get("recent_paper_count"),
            "n_observations": item.get("observation_count"),
            "default_task": item.get("default_task"),
            "modality": item.get("modality"),
            "introducing_paper": item.get("introducing_paper"),
        }
        for item in listing.get("items") or []
    ]
    return _filter_embedded_papers(
        {
            "query": query,
            "type_filter": "benchmark",
            "total_results": listing.get("total"),
            "results": results,
        }
    )


async def search_lacuna(
    query: str,
    search_type: SearchTypeParam = "all",
    limit: int = 10,
    offset: int = 0,
    author_id_or_url: AuthorFilterRef = None,
    date_from: str | None = None,
    date_to: str | None = None,
    venue: str | None = None,
    sort: str = "relevance",
    ranking_profile: str | None = None,
    fields: str | None = None,
    resource_kind: str | list[str] | None = None,
    provider: str | list[str] | None = None,
    tag: str | list[str] | None = None,
    exclude_tag: str | list[str] | None = None,
    include_snippet: bool = False,
    task: str = "",
    modality: str = "",
    family: str = "",
    reproducible_only: bool = False,
) -> dict[str, Any]:
    """Search Lacuna's ML/AI corpus for papers, research directions,
    authors, venues, institutions, novel research hypotheses, and research
    resources (GitHub code repositories, Hugging Face datasets and models,
    demos, and benchmark leaderboards).

    Scope covers ML/AI research, GPU/accelerator hardware architecture and
    systems performance papers (arXiv cs.AR, cs.PF: GPU microbenchmarking,
    Tensor Cores, memory hierarchy, compilers), open-source ML
    implementations, models, datasets, and benchmarks (including training
    frameworks, GPU kernels such as NVIDIA/cutlass, deepseek-ai/DeepGEMM,
    flashinfer-ai/flashinfer, and triton-lang/triton, inference engines,
    model configs/lineage, and dataset schemas). Do not call this for non-ML
    web/SQL/UI syntax errors, clinical trials, wet-lab biology, econometrics,
    biographies, or general news.

    Start here when you do not already have an ID. If you have an arXiv ID,
    DOI, or arXiv/DOI/OpenReview URL, call get_paper directly (or pass it as
    query to fetch that exact paper); for leaderboards/SOTA on a named
    benchmark, call get_resource directly (or search_benchmarks to discover
    one).

    Set search_type to match the question (`all`, `paper`, `cluster`,
    `author`, `institution`, `venue`, `hypothesis`, or `resource`):
    - `paper`: literature (returns canonical Lacuna `url` and `identifiers`;
      set `include_snippet=True` for an abstract/summary excerpt, then call
      get_paper). Always link `[Title](url)` when citing papers.
    - `cluster`: research directions ("who works on X", field maps -> get_direction).
    - `author` / `institution` / `venue`: people, labs, conferences.
    - `hypothesis`: novel ML/AI research ideas (`search_type="hypothesis"` -> get_hypothesis).
    - `resource`: linked GitHub codebases, Hugging Face datasets/models, demos,
      and benchmarks (-> get_resource).

    Resources & benchmarks:
    - `resource_kind` accepts `codebase`, `dataset`, `model`, `demo` (one or a
      list), or `benchmark` (standalone only; cannot combine with other kinds,
      provider, tags, dates, or venue). Use `resource_kind="dataset"` with
      `provider="huggingface"` for training/eval datasets, `"codebase"` for
      implementations, and `"model"` for checkpoints.
    - `provider` accepts `github`, `huggingface`, or `zenodo` (setting
      `resource_kind` or `provider` restricts results to resources).
    - `tag` / `exclude_tag` filter Lacuna labels (e.g. `stage:sft`,
      `role:sft-dataset`, `domain:math-reasoning`,
      `exclude_tag="hygiene:eval-holdout"`).
    - Benchmark-only filters: `task`, `modality`, `family`,
      `reproducible_only=True` (allows `query=""`; `sort`: `relevance`,
      `popular`, or `trending`).

    Ranking, sorting & filters:
    - `ranking_profile`: `default`/`lexical` (hybrid lexical+semantic for
      relevance-sorted papers when `fields` is unset), `semantic` (paper/all
      only; no year sort or `fields`), or `bm25_title_abstract`/`bm25`.
    - `sort`: `relevance` (default), `year_desc`, `year_asc` for papers/all;
      `relevance`, `popular`, `linked`, `updated` for resources.
    - `date_from` / `date_to`: inclusive YYYY, YYYY-MM, or YYYY-MM-DD bounds.
    - `venue`: conference acronym or venue key (e.g. "NeurIPS", "ICLR"); pass
      years via `date_from`/`date_to`.
    - `author_id_or_url`: restrict `search_type="paper"` to one author.
    - `fields`: optional lexical field weights (e.g. `"title^4,abstract"`;
      0 < weight <= 100; supported: title, abstract, summary, concepts, name,
      top_names, venue, plus description, topics, provider_key, paper_titles
      for resources).
    """
    normalized_type = _normalize_search_type(search_type)
    if author_id_or_url is not None and normalized_type != "paper":
        raise ValueError("author_id_or_url requires search_type='paper'")
    resource_kinds = _normalize_str_list(resource_kind)
    providers = _normalize_str_list(provider)
    tags = _normalize_str_list(tag)
    exclude_tags = _normalize_str_list(exclude_tag)
    if normalized_type in {"all", "resource"} and "benchmark" in {
        kind.strip().lower() for kind in resource_kinds
    }:
        if len(resource_kinds) > 1:
            raise ValueError(
                "resource_kind='benchmark' cannot be combined with other kinds; "
                "search benchmarks on their own."
            )
        normalized_type = "benchmark"
        resource_kinds = []
    if normalized_type == "benchmark":
        ignored = {
            "resource_kind": resource_kinds,
            "provider": providers,
            "tag": tags,
            "exclude_tag": exclude_tags,
            "date_from": date_from,
            "date_to": date_to,
            "venue": venue,
            "fields": fields,
        }
        unsupported = [name for name, value in ignored.items() if value]
        if unsupported:
            raise ValueError(f"{', '.join(unsupported)} not supported for benchmark search.")
        _normalize_ranking_profile(ranking_profile, normalized_type)
        benchmark_sort = str(sort or "relevance").strip().lower()
        if benchmark_sort not in _BENCHMARK_SEARCH_SORTS:
            valid = ", ".join(sorted(_BENCHMARK_SEARCH_SORTS))
            raise ValueError(f"Invalid sort {sort!r} for benchmarks. Valid values: {valid}")
        filters = {"task": task, "modality": modality, "family": family}
        filters = {key: value.strip() for key, value in filters.items() if value.strip()}
        if filters or reproducible_only or benchmark_sort != "relevance":
            return await _filtered_benchmark_search(
                query,
                filters=filters,
                reproducible_only=reproducible_only,
                sort=_BENCHMARK_SEARCH_SORTS[benchmark_sort],
                limit=max(1, min(limit, SEARCH_MAX_LIMIT)),
                offset=max(0, offset),
            )
    elif task or modality or family or reproducible_only:
        raise ValueError(
            "task, modality, family and reproducible_only apply only to benchmarks; "
            "add search_type='resource' and resource_kind='benchmark'."
        )
    # Nonempty filters restrict an "all" search to resources; the server validates values.
    resource_only = normalized_type == "resource" or (
        normalized_type == "all"
        and any(value.strip() for value in [*resource_kinds, *providers, *tags, *exclude_tags])
    )
    validation_type = "resource" if resource_only else normalized_type
    if resource_only:
        unsupported = [
            name
            for name, value in (("date_from", date_from), ("date_to", date_to), ("venue", venue))
            if value
        ]
        if unsupported:
            raise ValueError(
                f"{', '.join(unsupported)} not supported for resource search; resources "
                "have no publication date or venue, so the server would return no results. "
                "Filter the linked papers instead."
            )
    venue, date_from, date_to = _normalize_venue_filter(venue, date_from, date_to)
    normalized_ranking_profile = _normalize_ranking_profile(ranking_profile, validation_type)
    normalized_sort = _normalize_sort(sort)
    if resource_only and normalized_sort not in _RESOURCE_SEARCH_SORTS:
        raise ValueError(
            f"sort {sort!r} is not supported for resource search; resources have no "
            "year. Use 'relevance', 'popular', 'linked', or 'updated' instead."
        )
    if not resource_only and normalized_sort not in _PAPER_SEARCH_SORTS:
        raise ValueError(
            f"sort {sort!r} is only supported for resource search "
            "(search_type='resource' or with resource_kind/provider filters)."
        )
    normalized_fields = _normalize_fields(fields, validation_type)
    if normalized_ranking_profile == "semantic" and normalized_fields is not None:
        raise ValueError(
            f"fields {fields!r} is not supported with ranking_profile "
            "'semantic'; the server would return embedding-based results and "
            "silently ignore fields. Use the default or bm25_title_abstract "
            "profile to control lexical fields."
        )
    if normalized_ranking_profile == "semantic" and normalized_sort != "relevance":
        raise ValueError(
            f"sort {sort!r} is not supported with ranking_profile 'semantic'; "
            "the server would silently ignore the sort and return results in "
            "semantic-score order. Use date_from/date_to to constrain recency "
            "while keeping semantic relevance ordering."
        )
    params: dict[str, Any] = {
        "q": query,
        "type": normalized_type,
        "limit": max(1, min(limit, SEARCH_MAX_LIMIT)),
        "offset": max(0, offset),
        "sort": normalized_sort,
        "ranking_profile": normalized_ranking_profile,
    }
    if date_from is not None:
        params["date_from"] = date_from
    if date_to is not None:
        params["date_to"] = date_to
    if venue:
        params["venue"] = venue
    if author_id_or_url is not None:
        params["author_id"] = extract_route_key(author_id_or_url, "author")
    if normalized_fields is not None:
        params["fields"] = normalized_fields
    if resource_kinds:
        params["kind"] = resource_kinds
    if providers:
        params["provider"] = providers
    if tags:
        params["tag"] = tags
    if exclude_tags:
        params["exclude_tag"] = exclude_tags
    if include_snippet:
        params["include_snippet"] = True

    payload = await api_payload("/api/v1/search", params=params)
    return _clean_search_paper_urls(_filter_embedded_papers(payload))


_WORK_VERSION_SUFFIX_RE = re.compile(r"(/work/[^/?#]+(?:/wrk_[^/?#]+)?)/version/art_[^/?#]+$")


def _promote_resource_lacuna_url(item: dict[str, Any]) -> dict[str, Any]:
    """Ensure non-benchmark resources expose their Lacuna ``/resource/...`` page as
    ``url`` while preserving GitHub/Hugging Face in ``external_url``.
    """
    site_origin = RUNTIME.config.site_url.rstrip("/")
    kind = str(item.get("kind") or item.get("resource_kind") or "").strip().lower()
    if kind == "benchmark":
        return item
    rid = str(item.get("resource_id") or item.get("id") or "").strip()
    raw_lacuna = str(item.get("lacuna_url") or item.get("context_url") or "").strip()
    if not raw_lacuna and rid.startswith("art_"):
        raw_lacuna = f"{site_origin}/resource/{rid}"
    if not raw_lacuna:
        return item
    abs_lacuna = make_absolute_lacuna_url(raw_lacuna, site_origin) or raw_lacuna
    current_url = str(item.get("url") or "").strip()
    updated = dict(item)
    if current_url and not current_url.startswith(site_origin):
        updated.setdefault("external_url", current_url)
    updated["url"] = abs_lacuna
    sep = "&" if "?" in abs_lacuna else "?"
    on_lacuna = updated.get("on_lacuna")
    if isinstance(on_lacuna, dict):
        on_lacuna = dict(on_lacuna)
        on_lacuna.setdefault("ask_url", f"{abs_lacuna}{sep}ask=1")
        updated["on_lacuna"] = on_lacuna
    elif kind in {"codebase", "dataset", "model", "demo", "resource"}:
        updated["on_lacuna"] = {
            "summary": f"{kind} page, linked papers & interactive Q&A",
            "ask_url": f"{abs_lacuna}{sep}ask=1",
        }
    return updated


def _clean_search_paper_urls(payload: dict[str, Any]) -> dict[str, Any]:
    """Use canonical ``/work/<slug>`` URLs on papers and ``/resource/...`` URLs on resources."""
    results = payload.get("results")
    if not isinstance(results, list):
        return payload
    cleaned_results = []
    for item in results:
        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type == "paper" and isinstance(item.get("url"), str):
                new_url = _WORK_VERSION_SUFFIX_RE.sub(r"\1", item["url"])
                if new_url != item["url"]:
                    item = {**item, "url": new_url}
            elif item_type == "resource":
                item = _promote_resource_lacuna_url(item)
        cleaned_results.append(item)
    return {**payload, "results": cleaned_results}


def _work_to_paper(payload: dict[str, Any]) -> dict[str, Any]:
    paper_id = payload.get("artifact_id") or payload.get("presentation_artifact_id")
    if not paper_id:
        raise ValueError("Work context is missing its paper artifact ID")
    return {
        **payload,
        "type": "paper",
        "id": paper_id,
        "artifact_id": paper_id,
        "context_key": f"paper:{paper_id}",
    }


def _strip_work_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in _WORK_INTERNAL_FIELDS and not (key in _OMIT_WHEN_EMPTY and value == [])
    }


def _filter_embedded_papers(value: Any) -> Any:
    if isinstance(value, list):
        return [_filter_embedded_papers(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "paper":
        value = _strip_work_fields(value)
    result = {}
    for key, item in value.items():
        # Embedded paper records may lack a type, so recognize them by their parent key.
        if key in {"papers", "related_papers"} and isinstance(item, list):
            item = [
                _strip_work_fields(paper) if isinstance(paper, dict) else paper for paper in item
            ]
        elif key == "paper" and isinstance(item, dict):
            item = _strip_work_fields(item)
        result[key] = _filter_embedded_papers(item)
    return result


def _paper_not_found(identifier: str) -> dict[str, Any]:
    # A paper outside the corpus is an answer, not a failure of the tool.
    return {
        "found": False,
        "identifier": identifier,
        "message": (
            f"No Lacuna paper matches {identifier!r}. Lacuna covers ML/AI research; "
            "the paper may be outside that corpus or not yet indexed. Try "
            "search_lacuna with the paper's title."
        ),
    }


def _paper_not_indexed(identifier: str, arxiv_record: dict[str, Any]) -> dict[str, Any]:
    # Lacuna holds only the paper's arXiv record: still a miss, but one that says what the paper is.
    return {
        "found": False,
        "identifier": identifier,
        "message": (
            "Lacuna has not fully indexed this paper yet, so it has no Lacuna page, summary, "
            "benchmarks or linked resources for it. arxiv_record holds the title, authors, year, "
            'abstract and arXiv link. Try view="fulltext" for text or excerpts when available. '
            "Add a query to target a passage."
        ),
        "arxiv_record": arxiv_record,
    }


async def _unindexed_paper_text(answer: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """The text of a paper Lacuna has not indexed, or ``answer``, its arXiv record, without it."""
    try:
        payload = await api_payload(
            "/api/v1/arxiv/fulltext",
            params={"arxiv_id": answer["arxiv_record"]["arxiv_url"], **params},
        )
    except LacunaMCPError:
        return {
            **answer,
            "message": (
                "Lacuna has not fully indexed this paper yet and could not read its text. "
                "arxiv_record holds the title, authors, year, abstract and arXiv link."
            ),
        }
    return {"identifier": answer["identifier"], **payload}


def _paper_url_not_recognized(url: str) -> dict[str, Any]:
    # A paper page on another site is a lookup that found nothing, not a bad call.
    return {
        "found": False,
        "identifier": url,
        "message": (
            f"get_paper cannot look up {url!r}. It reads Lacuna paper URLs and "
            "arXiv, DOI and OpenReview URLs. For a paper page on another site, "
            "call search_lacuna with the paper's title, or pass its arXiv ID or DOI."
        ),
    }


async def _resource_for_paper_id(artifact_id: str, *, query: str = "") -> dict[str, Any] | None:
    """Return the resource card when an ID given to get_paper names a resource.

    Papers and resources share the art_ prefix, and resource search results
    carry resource IDs, so callers often pass one to get_paper.
    """
    try:
        payload = await _fetch_resource_view(artifact_id, view="context", query=query)
    except LacunaMCPError:
        return None
    kind = payload.get("kind") or "resource"
    payload["note"] = (
        f"{artifact_id} is a {kind}, not a paper, so this is its resource card. "
        "Use get_resource with this ID for its README, file tree or files."
    )
    return payload


def _fulltext_unavailable(artifact_id: str, detail: str | None) -> dict[str, Any]:
    # A paper Lacuna has no text for is an answer, not a failure of the tool.
    reason = detail or "Lacuna holds no text for this paper."
    return {
        "available": False,
        "fulltext_available": False,
        "artifact_id": artifact_id,
        "view": "fulltext",
        "message": (
            f"{reason} The default view still has Lacuna's summary, and its "
            "identifiers (DOI, arXiv ID) point to the publisher's copy."
        ),
    }


def _is_fulltext_fallback_error(exc: LacunaMCPError) -> bool:
    if exc.reason == "fulltext_unavailable":
        return True
    if exc.status_code in {404, 502, 503, 504}:
        return True
    if isinstance(exc.__cause__, httpx.TimeoutException):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "timeout" in msg


async def _fulltext_fallback(artifact_id: str, exc: LacunaMCPError) -> dict[str, Any]:
    detail = exc.detail or str(exc) or None
    payload = _fulltext_unavailable(artifact_id, detail)
    try:
        ctx = await _paper_payload(
            artifact_id,
            _PAPER_VIEW_ROUTES["context"],
            params={"view": "compact", "figure_limit": 0, "include_resources": False},
        )
    except LacunaMCPError:
        return payload
    for key in (
        "title",
        "abstract",
        "summary_markdown",
        "url",
        "arxiv_id",
        "doi",
        "year",
        "venue",
    ):
        if ctx.get(key) is not None:
            payload[key] = ctx[key]
    return payload


def _blog_unavailable(artifact_id: str, detail: str | None) -> dict[str, Any]:
    # A paper without a generated summary yet is an answer, not a failure of the tool.
    reason = detail or "No blog found for this paper."
    return {
        "available": False,
        "artifact_id": artifact_id,
        "view": "blog",
        "message": (
            f"{reason} Call get_paper with the default view (context) for the "
            'abstract and metadata, or view="fulltext" to read the paper itself.'
        ),
    }


async def _resolve_external_paper(identifier: str) -> str | dict[str, Any]:
    """Return the Lacuna artifact ID for an arXiv ID, DOI or arXiv/DOI/OpenReview URL.

    Returns the answer to give instead when Lacuna has no paper with that identifier.
    """
    payload = await api_payload(
        "/api/v1/search", params={"q": identifier, "type": "paper", "limit": 1}
    )
    results = payload.get("results") or []
    # The API marks an identifier hit; anything else is only a text match.
    if results and results[0].get("matched_identifier"):
        artifact_id = results[0].get("artifact_id") or results[0].get("id")
        if artifact_id:
            return str(artifact_id)
    arxiv_record = (payload.get("identifier_missing") or {}).get("record")
    if arxiv_record:
        return _paper_not_indexed(identifier, arxiv_record)
    return _paper_not_found(identifier)


async def _paper_payload(
    artifact_id_or_url: str,
    route_template: str,
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifact_id = extract_paper_id(artifact_id_or_url)
    payload = await api_payload(
        route_template.format(artifact_id=path_segment(artifact_id)),
        params=params,
    )
    # Some paper views omit "type", so strip their top-level fields explicitly.
    payload = _strip_work_fields(payload)
    payload["artifact_id"] = artifact_id
    return _filter_embedded_papers(payload)


async def get_hypothesis(
    hypothesis_id_or_url: HypothesisRef,
    view: HypothesisView = "context",
) -> dict[str, Any]:
    """Fetch a generated novel ML/AI research proposal from Lacuna.

    Use after search_lacuna(search_type="hypothesis") to inspect a proposal.

    view selects the response shape:

    - "context" (default, recommended): compact single-fetch proposal context —
      summary_markdown, abstract, and linked directions, with the raw upstream
      record (whose markdown duplicates summary_markdown) dropped server-side.
    - "full": the server's version record, including version history and signal
      counts. Proposal bodies are in versions[].markdown. Use only when you need
      versions or signals.
    """
    normalized_view = _normalize_view(view, _HYPOTHESIS_VIEW_ROUTES)
    hypothesis_id = extract_hypothesis_id(hypothesis_id_or_url)
    quoted_hypothesis_id = path_segment(hypothesis_id)
    if normalized_view == "context":
        payload = await api_object(
            f"/api/v1/context/hypothesis/{quoted_hypothesis_id}",
            params={"view": "compact"},
        )
        payload["hypothesis_id"] = hypothesis_id
        return payload
    payload = await api_payload(f"/api/v1/hypotheses/{quoted_hypothesis_id}")
    payload["hypothesis_id"] = hypothesis_id
    return payload


def _set_cluster_number(payload: dict[str, Any], cluster_id: int | str) -> None:
    """Report the cluster number, also when the call named the direction by page ID."""
    if isinstance(cluster_id, int):
        payload["cluster_id"] = cluster_id
    else:
        payload.setdefault("cluster_id", payload.get("id", cluster_id))


async def get_direction(
    cluster_id_or_url: DirectionRef,
    view: DirectionView = "context",
) -> dict[str, Any]:
    """Describe one research direction: what it is, who leads it, what is nearby.

    Use for "who works on X", "what is the state of X" and "what is adjacent to
    X", after search_lacuna(search_type="cluster") finds the direction. The
    context names the direction's leading authors, key papers and related
    directions.

    Use a numeric cluster ID (for example 25005) or a Lacuna direction URL.

    view selects the response shape (`context` typically contains the fields
    `full` provides plus the agent-oriented summary content):

    - "context" (default, recommended): compact agent-oriented summary with
      summary_markdown, capped papers/authors/related_directions, and
      truncation markers.
    - "full": raw upstream cluster record only. Cheaper than context when you
      only need basic cluster metadata.
    """
    cluster_id = extract_cluster_id(cluster_id_or_url)
    normalized_view = _normalize_view(view, _DIRECTION_VIEW_ROUTES)
    route_template = _DIRECTION_VIEW_ROUTES[normalized_view]
    params = {"view": "compact"} if normalized_view == "context" else None
    payload = await api_payload(route_template.format(cluster_id=cluster_id), params=params)
    _set_cluster_number(payload, cluster_id)
    return _filter_embedded_papers(payload)


async def get_direction_papers(
    cluster_id_or_url: DirectionRef,
    page: int = 1,
    limit: int = 20,
    view: DirectionPapersView = "compact",
    query: str = "",
    sort: str = "default",
    date_from: str = "",
    date_to: str = "",
    venue: str | list[str] = "",
    include_abstract: bool = False,
) -> dict[str, Any]:
    """Fetch paginated, filterable papers in a Lacuna research direction/cluster.

    Filter and sort server-side instead of fetching large pages:
    - `query`: keyword filter across paper title, abstract, and venue.
    - `sort`: "default", "recent" (newest first), "citations" (most cited), or "year_asc".
    - `date_from` / `date_to`: inclusive YYYY, YYYY-MM, or YYYY-MM-DD bounds.
    - `venue`: conference/journal substring filter; accepts a single venue,
      comma-separated string, or list (e.g. "ICLR,NeurIPS" or ["ICLR", "NeurIPS"])
      to match any listed venue.
    - `include_abstract`: return full abstracts in compact view (default False -> 240-char snippet).

    view selects the per-paper shape:
    - "compact" (default, recommended): citation-ready rows (id, url, title,
      year, published_date, venue, citations, authors, abstract snippet).
    - "full": complete upstream paper records (much larger).
    """
    cluster_id = extract_cluster_id(cluster_id_or_url)
    normalized_view = _normalize_view(view, _DIRECTION_PAPERS_VIEW_ROUTES)
    params: dict[str, Any] = {
        "page": max(1, page),
        "limit": max(1, min(limit, DIRECTION_PAPERS_MAX_LIMIT)),
        "view": _DIRECTION_PAPERS_VIEW_ROUTES[normalized_view],
    }
    if query.strip():
        params["q"] = query.strip()
    if sort.strip() and sort.strip().lower() != "default":
        params["sort"] = sort.strip().lower()
    if date_from.strip():
        params["date_from"] = date_from.strip()
    if date_to.strip():
        params["date_to"] = date_to.strip()
    venue_str = (
        ",".join(str(v).strip() for v in venue if str(v).strip())
        if isinstance(venue, list)
        else str(venue or "").strip()
    )
    if venue_str:
        params["venue"] = venue_str
    if include_abstract:
        params["include_abstract"] = True
    payload = await api_payload(
        f"/api/v1/clusters/{cluster_id}/papers",
        params=params,
    )
    _set_cluster_number(payload, cluster_id)
    return _filter_embedded_papers(payload)


async def get_paper(
    artifact_id_or_url: PaperRef,
    view: PaperView = "context",
    figure_limit: int | None = None,
    include_resources: bool = True,
    offset: int = 0,
    max_chars: int | None = None,
    query: str = "",
) -> dict[str, Any]:
    """Fetch one ML/AI paper: its Tiptree summary, authors, venue, figures,
    linked resources, benchmark scores, open-licensed full text, or relevant
    query excerpts.

    Accepts a Lacuna artifact ID or paper URL from search_lacuna, or an outside
    identifier for the same paper: an arXiv ID (2310.06825), a DOI, or an
    arXiv, DOI or OpenReview URL. Use this when the user names a specific paper
    or after a search. For an outside identifier that is not in Lacuna's ML/AI
    corpus, the result is `found: false` with a note saying so; a paper Lacuna
    has not fully indexed yet also returns its title, authors and abstract in
    `arxiv_record`. For that record, `fulltext` tries to read the arXiv copy and
    falls back to the abstract if unavailable. Start with the
    default `context` view (summary, metadata, linked directions, resources, and
    benchmarks) before requesting `fulltext`. When a result includes linked
    directions, resources, or benchmarks, follow up with get_direction or
    get_resource instead of re-searching.

    include_resources adds linked resources (code repositories, datasets, models,
    and demos) and 3-tier `implementations` (`official_code`,
    `library_implementations` with `path`/`symbol`/`start_line` pointers in
    indexed repos, and `community_implementations`) in context and full views by
    default. Pass False to omit them; other views ignore this option. In context
    view, `implementations` and `resources` appear near the top of the payload
    and GitHub repos already listed in `implementations` are deduplicated from
    `resources`. Pass a resource entry's id or owner/repo slug to get_resource
    for further details.

    view selects the response shape. `context` requests Lacuna's compact
    agent-oriented context by default, while the four single-field views
    (blog/figures/concepts/neighbors) return isolated sub-resources:

    - "context" (default, recommended): agent-oriented summary with
      summary_markdown, authors, a small figure preview (each with a per-figure
      `lacuna_url` anchor like `#figure-1`), and an `on_lacuna` summary of
      available figures, code implementations, and benchmarks with `#figures`,
      `#code`, and `#benchmarks` deep links. Start here for almost everything;
      when referencing a specific diagram, plot, table, codebase, or score, link
      directly to that figure's `lacuna_url` or section URL on Lacuna. Available
      versions are included when present; to read another version, use its
      artifact ID from the returned version list.
    - "full": raw upstream paper record. Cheaper than context when you only
      need basic metadata.
    - "preview": compact card with unique fields `excerpt`, `excerpt_kind`,
      `bookmarked`. Use for citation-style display.
    - "blog": just the summary_markdown content, without the rest of the
      context envelope. A paper without a generated summary yet returns
      `available: false`.
    - "figures": just the figures list.
    - "concepts": just the concepts list.
    - "neighbors": just the related-papers list.
    - "fulltext": license-gated paper text access. For works carrying a verified
      Creative Commons redistribution license (CC BY, CC BY-SA, or CC0, such as
      CC-licensed arXiv preprints, PMLR, and ACL Anthology), returns the text
      (`mode="fulltext"`, paged with `offset` and `max_chars`) together with
      `license_url` and canonical source attribution. For works under arXiv's
      default non-exclusive license, non-commercial terms, or publisher
      copyright, complete works are never served; instead returns BM25-ranked
      relevant excerpts matching `query` (`mode="excerpts"`, up to 8,000 chars
      and capped at 25% of the paper, non-paginatable) plus canonical links to
      arXiv, OpenReview, or DOI. Pass `query` (for example `"sliding window
      attention"` or `"GRPO loss equation"`) to target specific sections,
      equations, or tables. Cite `paper.url` for indexed papers. For a paper
      with only an arXiv record, cite `arxiv_record.arxiv_url` and skip the
      visual card because there is no Lacuna page.
    - "benchmarks": every benchmark score the paper reports, split into its own
      results (`proposed`) and the ones it compares against (`comparators`),
      each with a verbatim source quote, plus training and evaluation compute
      and reproducibility details when Lacuna has them.

    figure_limit (context view only) caps the figure preview (server default 3).
    Pass 0 to suppress figure previews while keeping a `figures_truncated` signal.

    Note: get_paper does not display a visual card to the user. Before your
    final answer, call show_lacuna_card(items=[...]) once with the 1-4 primary
    papers/resources you cite.
    """
    normalized_view = _normalize_view(view, _PAPER_VIEW_ROUTES)
    route_template = _PAPER_VIEW_ROUTES[normalized_view]
    params: dict[str, Any] | None = None
    if normalized_view in {"context", "full"}:
        params = {"include_resources": include_resources}
    if normalized_view == "context":
        params["view"] = "compact"
        if figure_limit is not None:
            if figure_limit < 0:
                raise ValueError("figure_limit must be greater than or equal to 0")
            params["figure_limit"] = figure_limit
    if offset < 0:
        raise ValueError("offset must be greater than or equal to 0")
    if normalized_view == "fulltext":
        params = {"offset": offset}
        if max_chars is not None:
            params["max_chars"] = max_chars
        if str(query or "").strip():
            params["q"] = str(query).strip()
    identifier = external_paper_identifier(artifact_id_or_url)
    if identifier is not None:
        resolved = await _resolve_external_paper(identifier)
        if isinstance(resolved, dict):
            if normalized_view == "fulltext" and "arxiv_record" in resolved:
                return await _unindexed_paper_text(resolved, params or {})
            return resolved
        artifact_id_or_url = resolved
    work_id = extract_work_page_id(artifact_id_or_url)
    if work_id is not None and normalized_view == "benchmarks":
        return _filter_embedded_papers(
            await api_payload(f"/api/v1/works/{path_segment(work_id)}/benchmarks")
        )
    if work_id is not None:
        context = await api_payload(
            f"/api/v1/context/work/{path_segment(work_id)}",
            params=params if normalized_view == "context" else {"view": "compact"},
        )
        context = _work_to_paper(context)
        if normalized_view == "context":
            return _compact_paper_context(_filter_embedded_papers(context))
        artifact_id_or_url = context["artifact_id"]
    try:
        artifact_id = extract_paper_id(artifact_id_or_url)
    except ValueError:
        if is_web_url(artifact_id_or_url):
            return _paper_url_not_recognized(artifact_id_or_url.strip())
        raise
    if any(ch.isspace() for ch in artifact_id):
        return _paper_not_found(artifact_id)
    try:
        result = await _paper_payload(artifact_id, route_template, params=params)
        if normalized_view == "context":
            return _compact_paper_context(result)
        return result
    except LacunaMCPError as exc:
        if exc.status_code == 404 and exc.detail == "Paper not found":
            resource = await _resource_for_paper_id(artifact_id, query=str(query or "").strip())
            if resource is not None:
                return resource
        if normalized_view == "fulltext" and _is_fulltext_fallback_error(exc):
            return await _fulltext_fallback(artifact_id, exc)
        if (
            normalized_view == "blog"
            and exc.status_code == 404
            and exc.detail == "No blog found for this paper"
        ):
            return _blog_unavailable(artifact_id, exc.detail)
        raise


_PAPER_CONTEXT_KEY_ORDER: tuple[str, ...] = (
    "type",
    "id",
    "artifact_id",
    "context_key",
    "title",
    "url",
    "markdown_url",
    "year",
    "conference",
    "venue",
    "published_date",
    "date_precision",
    "identifiers",
    "authors",
    "implementations",
    "resources",
    "benchmarks",
    "abstract",
    "summary_markdown",
    "directions",
    "directions_truncated",
    "figures",
    "figures_total",
    "figures_truncated",
    "version_count",
    "versions",
    "versions_total",
    "versions_truncated",
)
_PAPER_CONTEXT_MAX_VERSIONS = 5


def _norm_resource_url(url: Any) -> str:
    return str(url or "").strip().rstrip("/").lower()


def _compact_paper_context(payload: dict[str, Any]) -> dict[str, Any]:
    """Front-load actionable fields (implementations, resources), deduplicate
    repos already listed in implementations, and bound versions in context view.
    """
    data = dict(payload)
    impls = data.get("implementations")
    if isinstance(impls, dict) and isinstance(data.get("resources"), list):
        impl_ids: set[str] = set()
        impl_urls: set[str] = set()
        for bucket in ("official_code", "library_implementations", "community_implementations"):
            entries = impls.get(bucket)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                for id_key in ("id", "artifact_id", "resource_id"):
                    val = entry.get(id_key)
                    if isinstance(val, str) and val.strip():
                        impl_ids.add(val.strip())
                for url_key in ("url", "external_url", "canonical_url"):
                    norm = _norm_resource_url(entry.get(url_key))
                    if norm:
                        impl_urls.add(norm)
        if impl_ids or impl_urls:
            deduped: list[Any] = []
            for res in data["resources"]:
                if isinstance(res, dict):
                    rid = str(res.get("id") or res.get("artifact_id") or "").strip()
                    rurls = {
                        _norm_resource_url(res.get(k))
                        for k in ("url", "external_url", "canonical_url")
                        if res.get(k)
                    }
                    if (rid and rid in impl_ids) or (rurls & impl_urls):
                        continue
                deduped.append(res)
            if deduped:
                data["resources"] = deduped
            else:
                data.pop("resources", None)

    versions = data.get("versions")
    if isinstance(versions, list):
        cleaned_versions = [
            {k: v for k, v in item.items() if v is not None and v != ""}
            if isinstance(item, dict)
            else item
            for item in versions
        ]
        if len(cleaned_versions) > _PAPER_CONTEXT_MAX_VERSIONS:
            data["versions_total"] = data.get("versions_total") or len(cleaned_versions)
            data["versions"] = cleaned_versions[:_PAPER_CONTEXT_MAX_VERSIONS]
            data["versions_truncated"] = True
        else:
            data["versions"] = cleaned_versions

    ordered: dict[str, Any] = {}
    for key in _PAPER_CONTEXT_KEY_ORDER:
        if key in data:
            ordered[key] = data[key]
    for key, value in data.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


async def get_resource(
    resource_id_or_url: ResourceRef,
    task: str = "",
    metric: str = "",
    split: str = "",
    regime: str = "",
    role: str = "",
    provenance: str = "",
    query: str = "",
    sort: str = "score",
    limit: int = 10,
    offset: int = 0,
    max_params_b: float | None = None,
    has_code: bool = False,
    has_weights: bool = False,
    exclude_tool_assisted: bool = False,
    view: ResourceView = "context",
    path: str = "",
    max_chars: int | None = None,
    include_quotes: bool = False,
) -> dict[str, Any]:
    """Fetch a Lacuna research resource: a code repository, dataset, model, demo,
    or benchmark.

    [All resources]
    - `resource_id_or_url`: resource ID (`art_...`), Lacuna `/resource/...` URL,
      owner/repo slug (`"NVIDIA/cutlass"`, `"nvidia/OpenMathReasoning"`), prefixed
      key (`"dataset:org/name"`, `"model:org/name"`), GitHub/HF URL, OR benchmark
      ID (`bmk_...`), `/benchmark/...` URL, or name (`"gsm8k"`, `"IN-1K"`, `"coco"`).
    - `view`, `query`, `limit`, `offset`: control response slice, filtering, and paging.

    [Repos / Datasets / Models / Demos]
    - `view`:
      - `"context"` (default, ~8-12 KB): compact brief with overview, quickstart
        snippets, repo_map, compact model/dataset/kernel summary, publications,
        benchmarks, truthful `available_views`, and `available_sections` counts.
        Pass `query` for top matches.
      - `"symbols"`: filterable, paged polyglot AST API symbols (`path`, `query`,
        `limit`, `offset`).
      - `"config"`: full untruncated model config/lineage/sibling diffs, dataset
        profile/playbook/splits, or kernel playbook.
      - `"readme"`: Markdown README / card text (`offset` in chars, `max_chars`).
      - `"tree"`: repository file tree (`path`, `query`, `limit`, `offset` in items).
      - `"search"`: intra-repo code/doc search (`query`, optional `path`, `limit`, `offset` in items).
      - `"file"`: read a specific source/config file (`path`, `offset` in chars, `max_chars`).
      - `"full"`: raw upstream resource record (respects `max_chars`).
    - Parameters: `path`, `max_chars` (ignored for benchmarks).

    [Benchmarks only]
    - `view`:
      - `"overview"` (~4-5 KB): facets + full cohort directory (tasks, metrics,
        splits, regimes, best scores, counts) — zero individual rows.
      - `"context"` (default, ~12 KB): top 3 matching leaderboards (`limit`/`offset`
        rows; pass `include_quotes=True` for verbatim evidence quotes),
        `other_leaderboards` directory, and compact `reproducible_baseline_summary`.
      - `"scores"`: paged raw paper observations (`limit`/`offset`, verbatim quotes).
      - `"baseline"`: full untruncated `evaluation_protocol`, `reproducible_baseline`,
        `verified_posttrain_recipes`, and `significance_cards`.
      - `"full"`: complete upstream benchmark record.
    - Parameters: `task`, `metric`, `split`, `regime`, `role`
      (`"proposed"|"baseline"|"ablation"|"unclear"`), `provenance`
      (`"measured"|"quoted"|"unclear"`), `sort` (`"score"|"year"`),
      `max_params_b`, `has_code`, `has_weights`, `exclude_tool_assisted`,
      `include_quotes`.

    Note: get_resource does not display a visual card to the user. Before your
    final answer, call show_lacuna_card(items=[...]) once with the 1-4 primary
    benchmarks/repos/papers you cite.
    """
    if is_benchmark_reference(resource_id_or_url):
        return await _benchmark_resource(
            resource_id_or_url,
            filters={
                "task": task,
                "metric": metric,
                "split": split,
                "regime": regime,
                "role": role.lower(),
                "provenance": provenance.lower(),
                "q": query,
            },
            sort=sort,
            limit=limit,
            offset=offset,
            max_params_b=max_params_b,
            has_code=has_code,
            has_weights=has_weights,
            exclude_tool_assisted=exclude_tool_assisted,
            view=str(view or "context"),
            include_quotes=include_quotes,
        )

    normalized_view = _normalize_view(view, _RESOURCE_VIEW_ROUTES)
    if offset < 0:
        raise ValueError("offset must be greater than or equal to 0")
    if max_chars is not None and max_chars < 1:
        raise ValueError("max_chars must be greater than or equal to 1")
    clean_query = str(query or "").strip()
    clean_path = str(path or "").strip()
    search_fallback_to_tree = False
    effective_view = normalized_view
    if normalized_view == "search" and not clean_query:
        effective_view = "tree"
        search_fallback_to_tree = True
    if normalized_view == "file" and not clean_path:
        raise ValueError("path is required when view='file'.")

    external_ref = extract_external_resource_ref(resource_id_or_url)
    if external_ref is not None:
        payload = await _resolve_external_resource(
            external_ref[0],
            external_ref[1],
            view=effective_view,
            path=clean_path,
            query=clean_query,
            limit=limit,
            offset=offset,
            max_chars=max_chars,
        )
    else:
        resource_id = extract_resource_id(resource_id_or_url)
        payload = await _fetch_resource_view(
            resource_id,
            view=effective_view,
            path=clean_path,
            query=clean_query,
            limit=limit,
            offset=offset,
            max_chars=max_chars,
        )
    if search_fallback_to_tree and payload.get("found") is not False:
        payload["fallback_from_view"] = "search"
        payload["note"] = (
            "view='search' requires a non-empty query; returned view='tree' so you can "
            "browse paths and pick a file or search term."
        )
    return payload


def _clip_full_resource_payload(payload: dict[str, Any], max_chars: int | None) -> dict[str, Any]:
    if max_chars is None:
        return payload
    truncated = False
    for field in ("content_text", "readme", "readme_excerpt", "summary_markdown"):
        val = payload.get(field)
        if isinstance(val, str) and len(val) > max_chars:
            payload[field] = val[:max_chars]
            truncated = True
    if truncated:
        payload["truncated"] = True
        payload["max_chars"] = max_chars
    return payload


async def _fetch_resource_view(
    resource_id: str,
    *,
    view: str,
    path: str = "",
    query: str = "",
    limit: int = 10,
    offset: int = 0,
    max_chars: int | None = None,
) -> dict[str, Any]:
    route = _RESOURCE_VIEW_ROUTES[view].format(resource_id=path_segment(resource_id))
    params: dict[str, Any] | None = None
    if view in {"context", "overview"}:
        if query:
            params = {"q": query, "limit": max(1, min(limit, 50))}
    elif view == "symbols":
        params = {"limit": max(1, min(limit, 200)), "offset": offset}
        if path:
            params["path"] = path
        if query:
            params["q"] = query
    elif view == "config":
        params = None
    elif view == "readme":
        params = {"offset": offset}
        if max_chars is not None:
            params["max_chars"] = max_chars
    elif view == "tree":
        params = {"limit": max(1, min(limit, 500)), "offset": offset}
        if path:
            params["path"] = path
        if query:
            params["q"] = query
    elif view == "search":
        params = {"q": query, "limit": max(1, min(limit, 50)), "offset": offset}
        if path:
            params["path"] = path
    elif view == "file":
        params = {"path": path, "offset": offset}
        if max_chars is not None:
            params["max_chars"] = max_chars
    elif view == "full" and max_chars is not None:
        params = {"max_chars": max_chars}

    try:
        payload = await api_payload(route, params=params)
    except LacunaMCPError as exc:
        if (
            view == "context"
            and exc.status_code == 404
            and (exc.detail or "").strip() == "Not Found"
        ):
            payload = await api_payload(f"/api/v1/resources/{path_segment(resource_id)}")
            payload["resource_id"] = resource_id
            return _promote_resource_lacuna_url(payload)
        if exc.status_code != 404 or view == "file":
            raise
        raise LacunaMCPError(
            f"Resource {resource_id!r} was not found. If this is a paper ID, use get_paper. "
            f"{RESOURCE_LOOKUP_HINT}",
            status_code=404,
        ) from exc
    payload["resource_id"] = resource_id
    payload = _promote_resource_lacuna_url(payload)
    if view == "full":
        return _clip_full_resource_payload(payload, max_chars)
    return payload


def _match_external_candidate(
    items: list[dict[str, Any]], raw_ref: str, search_slug: str
) -> dict[str, Any] | None:
    ref_low = raw_ref.strip().lower().rstrip("/")
    slug_low = search_slug.strip().lower().rstrip("/")
    want_dataset = "/datasets/" in ref_low or ref_low.startswith("dataset:")
    want_github = "github.com/" in ref_low or ref_low.startswith("github:")

    def _score_item(item: dict[str, Any]) -> tuple[int, int, int] | None:
        url = str(item.get("url") or item.get("canonical_url") or "").strip().lower().rstrip("/")
        pkey = str(item.get("provider_key") or "").strip().lower()
        pkey_bare = pkey.split(":", 1)[1] if ":" in pkey else pkey
        title = str(item.get("title") or "").strip().lower()
        kind = str(item.get("kind") or item.get("resource_kind") or "").strip().lower()
        provider = str(item.get("provider") or "").strip().lower()
        if not (url == ref_low or pkey == ref_low or pkey_bare == slug_low or title == slug_low):
            return None
        kind_bonus = 0
        if (want_dataset and kind == "dataset") or (want_github and provider == "github"):
            kind_bonus = 2
        elif url == ref_low or pkey == ref_low:
            kind_bonus = 1
        pop = int(item.get("stars") or 0) * 10 + int(item.get("downloads") or 0)
        return (kind_bonus, int(item.get("linked_paper_count") or 0), pop)

    best: tuple[tuple[int, int, int], dict[str, Any]] | None = None
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        score = _score_item(item)
        if score is not None and (best is None or score > best[0]):
            best = (score, item)
    return best[1] if best is not None else None


def _resource_source_urls(raw_ref: str, slug: str) -> list[str]:
    """Where an outside resource reference lives, or could live for a bare owner/repo."""
    if is_web_url(raw_ref):
        return [raw_ref]
    prefix = raw_ref.split(":", 1)[0].lower() if ":" in raw_ref else ""
    if prefix == "dataset":
        return [f"https://huggingface.co/datasets/{slug}"]
    if prefix in {"model", "huggingface", "hf"}:
        return [f"https://huggingface.co/{slug}"]
    if prefix in {"codebase", "software", "github"}:
        return [f"https://github.com/{slug}"]
    return [f"https://github.com/{slug}", f"https://huggingface.co/{slug}"]


def _resource_not_found(raw_ref: str, slug: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    # A repository or dataset Lacuna does not hold is an answer, not a failure of the tool.
    return {
        "found": False,
        "identifier": raw_ref,
        "message": (
            f"Lacuna has no resource for {raw_ref!r}. It may still exist: Lacuna holds only "
            "part of GitHub and Hugging Face. Read it at its source if you can, or call "
            "search_lacuna with the project's name to find its paper."
        ),
        "possible_urls": _resource_source_urls(raw_ref, slug),
        "closest_matches": [
            {
                "id": item["id"],
                "title": item["title"],
                "kind": item.get("kind") or item.get("resource_kind"),
                "url": item.get("url") or item.get("canonical_url"),
            }
            for item in items[:3]
            if item.get("id") and item.get("title")
        ],
    }


async def _resolve_external_resource(
    raw_ref: str,
    search_slug: str,
    *,
    view: str = "context",
    path: str = "",
    query: str = "",
    limit: int = 10,
    offset: int = 0,
    max_chars: int | None = None,
) -> dict[str, Any]:
    resolved_id: str | None = None
    try:
        resolve_params: dict[str, Any] = {"ref": raw_ref}
        if view != "full":
            resolve_params["id_only"] = "true"
        payload = await api_payload("/api/v1/resources/resolve", params=resolve_params)
        rid = payload.get("id") or payload.get("resource_id")
        if rid:
            resolved_id = str(rid)
            if view == "full":
                payload["resource_id"] = resolved_id
                return _clip_full_resource_payload(payload, max_chars)
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise

    if resolved_id is not None:
        return await _fetch_resource_view(
            resolved_id,
            view=view,
            path=path,
            query=query,
            limit=limit,
            offset=offset,
            max_chars=max_chars,
        )

    listing = await api_payload("/api/v1/resources", params={"q": search_slug, "limit": 10})
    items = [
        item
        for item in (listing.get("items") or listing.get("results") or [])
        if isinstance(item, dict)
    ]
    matched = _match_external_candidate(items, raw_ref, search_slug)
    if matched is not None:
        matched_id = str(matched["id"])
        return await _fetch_resource_view(
            matched_id,
            view=view,
            path=path,
            query=query,
            limit=limit,
            offset=offset,
            max_chars=max_chars,
        )

    return _resource_not_found(raw_ref, search_slug, items)


# A popular benchmark has dozens of leaderboards with hundreds of papers each;
# GSM8K alone is over 600 KB. Only the largest few are returned in full.
_LEADERBOARDS_SHOWN = 5

_PARAM_SCALE_RE = re.compile(
    r"(?:^|[^a-z0-9.])(\d+(?:\.\d+)?)\s*([bm])(?=\b|[-_/+)]|$)(?!\s*(?:tokens?|tok\b|bytes?|samples?|rows?|examples?|steps?|iters?|epochs?|params?\s+dataset))",
    re.IGNORECASE,
)
_TOOL_ASSISTED_RE = re.compile(
    r"\b(?:lean\s*4?|isabelle|coq|hol\s*light|prover|theorem\s+prover|formal\s+verif|"
    r"code[\s_-]*interpreter|tool[\s_-]*integrated|tool[\s_-]*assisted|\btir\b|python\s+exec|"
    r"mcts|tree[\s_-]*search|best[\s_-]*of[\s_-]*\d+|maj@(?:[2-9]|\d{2,})|pass@(?:[2-9]|\d{2,})|"
    r"cons@(?:[2-9]|\d{2,})|self[\s_-]*consistency|multi[\s_-]*agent)\b",
    re.IGNORECASE,
)


def _infer_params_b(text: str) -> float | None:
    """Infer total model parameter scale in billions from a model/method string."""
    if not text:
        return None
    matches: list[float] = []
    for match in _PARAM_SCALE_RE.finditer(text):
        num = float(match.group(1))
        unit = match.group(2).lower()
        val_b = num if unit == "b" else num / 1000.0
        if 0.01 <= val_b <= 5000.0:
            matches.append(val_b)
    if not matches:
        return None
    return max(matches)


def _is_tool_or_search_assisted(point: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(point.get(k) or "")
        for k in ("method", "model", "regime", "setting", "title", "source_quote")
    )
    return bool(_TOOL_ASSISTED_RE.search(haystack))


_OTHER_LEADERBOARDS_MAX = 15
_BENCHMARK_QUOTE_PREVIEW_CHARS = 200


def _compact_benchmark_point(
    point: dict[str, Any],
    *,
    is_observation: bool = False,
) -> dict[str, Any]:
    item = dict(point)
    if "paper_id" in item:
        item.pop("paper", None)
    if "published_date" in item:
        item.pop("date", None)
    ev = item.get("evidence")
    if isinstance(ev, dict):
        ev_copy = dict(ev)
        sq = ev_copy.get("source_quote")
        if isinstance(sq, str) and len(sq) > _BENCHMARK_QUOTE_PREVIEW_CHARS:
            ev_copy["source_quote"] = sq[:_BENCHMARK_QUOTE_PREVIEW_CHARS].rstrip() + "…"
        if "provenance" in item:
            ev_copy.pop("provenance", None)
        item["evidence"] = ev_copy
    if is_observation:
        item.pop("claim_index", None)
        item.pop("is_paper_local", None)
        if "paper_id" in item:
            item.pop("work_id", None)
        if "metric_label" in item:
            item.pop("metric", None)
        if "task_label" in item:
            item.pop("task", None)
        if isinstance(item.get("value"), int | float):
            item.pop("numeric_value", None)
        comp = item.get("compute")
        if isinstance(comp, dict):
            comp_clean = {k: v for k, v in comp.items() if k != "quote" and v is not None}
            if comp_clean:
                item["compute"] = comp_clean
            else:
                item.pop("compute", None)
    return item


def _annotate_and_filter_points(
    points: list[dict[str, Any]],
    *,
    query: str = "",
    max_params_b: float | None = None,
    has_code: bool = False,
    has_weights: bool = False,
    exclude_tool_assisted: bool = False,
) -> list[dict[str, Any]]:
    query_words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 2]
    annotated: list[dict[str, Any]] = []
    for point in points:
        item = dict(point)
        raw_pb = item.get("params_b")
        if isinstance(raw_pb, int | float) and not isinstance(raw_pb, bool) and raw_pb > 0:
            params_b: float | None = float(raw_pb)
        else:
            params_b = _infer_params_b(
                " ".join(str(item.get(k) or "") for k in ("method", "model", "setting"))
            )
        if params_b is not None:
            item["inferred_params_b"] = round(params_b, 3)
        tool_assisted = _is_tool_or_search_assisted(item)
        if tool_assisted:
            item["tool_or_search_assisted"] = True
        if max_params_b is not None and (params_b is None or params_b > max_params_b):
            continue
        if has_code and not item.get("has_code"):
            continue
        if has_weights and not item.get("has_weights"):
            continue
        if exclude_tool_assisted and tool_assisted:
            continue
        annotated.append(item)
    if query_words:
        matched = [
            item
            for item in annotated
            if all(
                w
                in " ".join(
                    str(item.get(k) or "")
                    for k in ("method", "model", "title", "setting", "regime")
                ).lower()
                for w in query_words
            )
        ]
        if matched:
            return matched
    return annotated


def _leaderboard_heading(cohort: dict[str, Any]) -> dict[str, Any]:
    keys = ("task", "metric_key", "metric_label", "unit", "higher_is_better", "split", "regime")
    heading = {key: cohort[key] for key in keys if cohort.get(key) is not None}
    raw_total = cohort.get("points_total")
    heading["scores_total"] = (
        int(raw_total)
        if isinstance(raw_total, int | float) and not isinstance(raw_total, bool)
        else len(cohort.get("points") or [])
    )
    return heading


def _leaderboard(
    cohort: dict[str, Any],
    sort: str,
    limit: int,
    *,
    offset: int = 0,
    query: str = "",
    max_params_b: float | None = None,
    has_code: bool = False,
    has_weights: bool = False,
    exclude_tool_assisted: bool = False,
) -> dict[str, Any]:
    points = [point for point in cohort.get("points") or [] if isinstance(point, dict)]
    scored = [point for point in points if isinstance(point.get("value"), int | float)]
    scored = _annotate_and_filter_points(
        scored,
        query=query,
        max_params_b=max_params_b,
        has_code=has_code,
        has_weights=has_weights,
        exclude_tool_assisted=exclude_tool_assisted,
    )
    # Without a known direction there is no "best"; keep the newest scores.
    if sort == "score" and isinstance(cohort.get("higher_is_better"), bool):
        order = "best_first"
        scored.sort(key=lambda point: point["value"], reverse=cohort["higher_is_better"])
    else:
        order = "newest_first"
        scored.sort(key=lambda point: str(point.get("published_date") or ""), reverse=True)
    result = _leaderboard_heading(cohort)
    if max_params_b is not None or has_code or has_weights or exclude_tool_assisted or query:
        result["scores_matching_filter"] = len(scored)
    if cohort.get("protocol_note"):
        result["protocol_note"] = cohort["protocol_note"]
    server_paged = "points_offset" in cohort
    page_points = scored[:limit] if server_paged else scored[offset : offset + limit]
    if offset > 0:
        result["scores_offset"] = offset
    next_off = (
        cohort.get("next_points_offset")
        if server_paged
        else (offset + len(page_points) if offset + len(page_points) < len(scored) else None)
    )
    if next_off is not None:
        result["next_scores_offset"] = next_off
    compact_scores = [_compact_benchmark_point(point) for point in page_points]
    return {**result, "order": order, "scores": compact_scores}


async def _benchmark_resource(
    reference: str,
    *,
    filters: dict[str, str],
    sort: str,
    limit: int,
    offset: int,
    max_params_b: float | None = None,
    has_code: bool = False,
    has_weights: bool = False,
    exclude_tool_assisted: bool = False,
    view: str = "context",
    include_quotes: bool = False,
) -> dict[str, Any]:
    _validate_collection_page(limit=limit, offset=offset, max_limit=AUTHOR_COLLECTION_MAX_LIMIT)
    if max_params_b is not None and max_params_b <= 0:
        raise ValueError(f"max_params_b must be positive, got {max_params_b!r}")
    filters = {key: value.strip() for key, value in filters.items() if value.strip()}
    norm_sort = (sort or "score").strip().lower()
    for name, value, allowed in (
        ("sort", norm_sort, _BENCHMARK_OBS_SORTS),
        ("role", filters.get("role"), _BENCHMARK_ROLES),
        ("provenance", filters.get("provenance"), _BENCHMARK_PROVENANCES),
    ):
        if value and value not in allowed:
            raise ValueError(
                f"Invalid {name} {value!r}. Valid values: {', '.join(sorted(allowed))}"
            )
    norm_view = (view or "context").strip().lower()
    if norm_view not in {"context", "overview", "scores", "baseline", "full"}:
        raise ValueError(
            f"Invalid benchmark view {view!r}. Valid values: context, overview, scores, baseline, full"
        )
    identifier = extract_benchmark_identifier(reference)
    api_view = {
        "context": "compact",
        "overview": "overview",
        "scores": "scores",
        "baseline": "baseline",
        "full": "complete",
    }[norm_view]
    params: dict[str, Any] = {
        "sort": norm_sort,
        "limit": limit,
        "offset": offset,
        "view": api_view,
        "include_quotes": bool(include_quotes or norm_view == "scores"),
        "points_limit": limit,
        "points_offset": offset,
        **filters,
    }
    if max_params_b is not None:
        params["max_params_b"] = max_params_b
    if has_code:
        params["has_code"] = True
    if has_weights:
        params["has_weights"] = True
    try:
        payload = await api_payload(f"/api/v1/benchmarks/{path_segment(identifier)}", params=params)
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise
        listing = await api_payload(
            "/api/v1/benchmarks", params={"q": identifier, "limit": 5, "view": "compact"}
        )
        return {
            "found": False,
            "kind": "benchmark",
            "message": f"Lacuna has no benchmark named {identifier!r}.",
            "closest_matches": [
                {key: item.get(key) for key in ("id", "name", "url", "paper_count")}
                for item in listing.get("items") or []
            ],
        }

    benchmark = payload.get("benchmark") or {}
    if norm_view in {"overview", "scores", "baseline"}:
        out: dict[str, Any] = {
            "resource_id": benchmark.get("id"),
            "kind": "benchmark",
            "view": norm_view,
            "provider": "lacuna",
            "title": benchmark.get("name"),
            "url": benchmark.get("url"),
            **{k: v for k, v in payload.items() if k != "benchmark"},
        }
        return _filter_embedded_papers(out)

    cohorts = [cohort for cohort in payload.get("cohorts") or [] if isinstance(cohort, dict)]
    all_cohorts = cohorts
    # The API applies these filters to the score list but not to cohorts.
    for name, keys in (
        ("metric", ("metric_key", "metric_label")),
        ("split", ("split",)),
        ("regime", ("regime",)),
    ):
        if name in filters:
            wanted = _filter_key(filters[name])
            cohorts = [
                cohort for cohort in cohorts if wanted in {_filter_key(cohort.get(k)) for k in keys}
            ]
    for group in (all_cohorts, cohorts):
        group.sort(
            key=lambda cohort: int(cohort.get("points_total") or len(cohort.get("points") or [])),
            reverse=True,
        )
    introducing = payload.get("introducing_paper") or benchmark.get("introducing_paper")
    observations = payload.get("observations") or {}
    if isinstance(observations, dict) and isinstance(observations.get("items"), list):
        obs_items = [p for p in observations["items"] if isinstance(p, dict)]
        if max_params_b is not None or has_code or has_weights or exclude_tool_assisted:
            obs_items = _annotate_and_filter_points(
                obs_items,
                max_params_b=max_params_b,
                has_code=has_code,
                has_weights=has_weights,
                exclude_tool_assisted=exclude_tool_assisted,
            )
        observations = {
            **observations,
            "items": (
                obs_items
                if include_quotes
                else [_compact_benchmark_point(p, is_observation=True) for p in obs_items]
            ),
        }
    shown_cap = 3 if norm_view == "context" else _LEADERBOARDS_SHOWN
    other_from_server = payload.get("other_cohorts") or []
    remaining_cohorts = cohorts[shown_cap:] if cohorts else all_cohorts
    other_headings = (
        list(other_from_server[:_OTHER_LEADERBOARDS_MAX])
        if other_from_server and not filters
        else [
            _leaderboard_heading(cohort) for cohort in remaining_cohorts[:_OTHER_LEADERBOARDS_MAX]
        ]
    )
    other_total = (
        len(other_from_server) if (other_from_server and not filters) else len(remaining_cohorts)
    )
    result: dict[str, Any] = {
        "resource_id": benchmark.get("id"),
        "kind": "benchmark",
        "view": norm_view,
        "provider": "lacuna",
        "title": benchmark.get("name"),
        "url": benchmark.get("url"),
        "facets": {
            "task": benchmark.get("default_task"),
            "modality": benchmark.get("modality"),
        },
        "metrics": {
            "papers": benchmark.get("paper_count"),
            "scores": benchmark.get("observation_count"),
        },
        "publications": [{**introducing, "relationship": "introduced"}] if introducing else [],
        "resources": payload.get("resources") or benchmark.get("resources") or [],
        "variants": [
            {key: variant.get(key) for key in ("id", "name", "url", "paper_count")}
            for variant in payload.get("variants") or []
        ],
        "leaderboards": [
            _leaderboard(
                cohort,
                norm_sort,
                limit,
                offset=offset,
                query=filters.get("q", ""),
                max_params_b=max_params_b,
                has_code=has_code,
                has_weights=has_weights,
                exclude_tool_assisted=exclude_tool_assisted,
            )
            for cohort in cohorts[:shown_cap]
        ],
        "other_leaderboards": other_headings,
        "scores": observations,
        "available_views": ["overview", "context", "scores", "baseline"],
    }
    if other_total > _OTHER_LEADERBOARDS_MAX:
        result["other_leaderboards_total"] = other_total
    if payload.get("reproducible_baseline_summary"):
        result["reproducible_baseline_summary"] = payload["reproducible_baseline_summary"]
    elif norm_view == "full" and payload.get("reproducible_baseline"):
        result["reproducible_baseline"] = payload["reproducible_baseline"]
    return _filter_embedded_papers(result)


# Common spellings of the names Lacuna stores, for filtering leaderboards.
_FILTER_KEY_ALIASES = {
    "accuracy": "top1accuracy",
    "zeroshot": "0shot",
    "oneshot": "1shot",
    "fiveshot": "5shot",
    "chainofthought": "cot",
    "finetuning": "finetuned",
    "sft": "finetuned",
    "linearprobing": "linearprobe",
    "validation": "val",
    "dev": "val",
}


def _filter_key(value: Any) -> str:
    key = re.sub(r"[^a-z0-9]+", "", str(value or "").lower())
    return _FILTER_KEY_ALIASES.get(key, key)


async def _fallback_entity_lookup(
    raw_ref: str,
    *,
    search_type: Literal["author", "institution"],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Resolve a human-readable author/institution name via /api/v1/search on 404."""
    clean = str(raw_ref or "").strip()
    if not clean or clean.startswith(("aut_", "art_", "wrk_")):
        return None, []
    try:
        search_res = await api_payload(
            "/api/v1/search",
            params={"q": clean, "type": search_type, "limit": 5},
        )
    except LacunaMCPError:
        return None, []
    results = [r for r in (search_res.get("results") or []) if isinstance(r, dict) and r.get("id")]
    if not results:
        return None, []
    clean_low = clean.casefold()
    exact = [
        r
        for r in results
        if str(r.get("name") or r.get("title") or "").strip().casefold() == clean_low
    ]
    if len(exact) == 1:
        return str(exact[0]["id"]), results
    if len(results) == 1:
        return str(results[0]["id"]), results
    return None, results


def _entity_not_found_candidates(
    raw_ref: str,
    *,
    entity_label: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "found": False,
        "identifier": raw_ref,
        "message": (
            f"No unique {entity_label} matched {raw_ref!r}. "
            + (
                "Pass one of the candidate IDs below."
                if candidates
                else f"Try search_lacuna(query={raw_ref!r}, search_type={entity_label!r})."
            )
        ),
        "candidates": [
            {
                k: c.get(k)
                for k in ("id", "name", "title", "affiliation", "n_papers", "url")
                if c.get(k) is not None
            }
            for c in candidates[:5]
        ],
    }


def _preserve_canonical_author_id(payload: dict[str, Any], requested_id: str) -> None:
    server_id = str(payload.get("author_id") or payload.get("id") or "").strip()
    if server_id.startswith("aut_"):
        payload["author_id"] = server_id
        if requested_id != server_id and not requested_id.startswith("aut_"):
            payload.setdefault("resolved_from_name", requested_id)
    else:
        payload["author_id"] = requested_id


def _preserve_canonical_institution_key(payload: dict[str, Any], requested_key: str) -> None:
    server_key = str(payload.get("institution_key") or payload.get("id") or "").strip()
    if re.fullmatch(r"[0-9a-f]{12}", server_key):
        payload["institution_key"] = server_key
        if requested_key != server_key and not re.fullmatch(r"[0-9a-f]{12}", requested_key):
            payload.setdefault("resolved_from_name", requested_key)
    else:
        payload["institution_key"] = requested_key


async def get_author_papers(
    author_id_or_url: AuthorRef,
    limit: int = DEFAULT_AUTHOR_LIST_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """List what one author has published, newest first, one page at a time.

    Use for "what has X worked on recently". Pass an author id, URL, or name.
    """
    _validate_collection_page(limit=limit, offset=offset, max_limit=AUTHOR_COLLECTION_MAX_LIMIT)
    author_id = extract_route_key(author_id_or_url, "author")
    try:
        payload = await api_payload(
            f"/api/v1/authors/{path_segment(author_id)}/papers",
            params={"limit": limit, "offset": offset},
        )
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise
        resolved_id, candidates = await _fallback_entity_lookup(author_id, search_type="author")
        if resolved_id is None:
            return _entity_not_found_candidates(
                author_id, entity_label="author", candidates=candidates
            )
        payload = await api_payload(
            f"/api/v1/authors/{path_segment(resolved_id)}/papers",
            params={"limit": limit, "offset": offset},
        )
        payload["resolved_from_name"] = author_id
        author_id = resolved_id
    _preserve_canonical_author_id(payload, author_id)
    return _filter_embedded_papers(payload)


async def get_author_directions(
    author_id_or_url: AuthorRef,
    limit: int = DEFAULT_AUTHOR_LIST_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """List the research directions one author publishes in, one page at a time.

    Use for "what areas does X work in" or to check whether a person is active
    in a given direction. Pass an author id, URL, or name.
    """
    _validate_collection_page(limit=limit, offset=offset, max_limit=AUTHOR_COLLECTION_MAX_LIMIT)
    author_id = extract_route_key(author_id_or_url, "author")
    try:
        payload = await api_payload(
            f"/api/v1/authors/{path_segment(author_id)}/directions",
            params={"limit": limit, "offset": offset},
        )
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise
        resolved_id, candidates = await _fallback_entity_lookup(author_id, search_type="author")
        if resolved_id is None:
            return _entity_not_found_candidates(
                author_id, entity_label="author", candidates=candidates
            )
        payload = await api_payload(
            f"/api/v1/authors/{path_segment(resolved_id)}/directions",
            params={"limit": limit, "offset": offset},
        )
        payload["resolved_from_name"] = author_id
        author_id = resolved_id
    _preserve_canonical_author_id(payload, author_id)
    return payload


async def get_author_context(
    author_id_or_url: AuthorRef,
    view: AuthorContextView = "context",
    include_neighbors: bool = False,
    papers_limit: int = 10,
    directions_limit: int = 8,
    offset: int = 0,
    max_chars: int = 20_000,
) -> dict[str, Any]:
    """Profile one researcher: their main papers and the directions they shaped.

    Use for "who is X in research terms" or "what is X known for".

    view selects the response shape:
    - "context" (default, ~7 KB): structured researcher card with 1-paragraph
      `profile_summary`, `profile_markdown_chars` length indicator, top
      `directions_limit` `impact_directions`, and recent `papers_limit` `papers`.
    - "profile": paged full narrative `profile_markdown` (`offset`, `max_chars`,
      `total_chars`, `next_offset`).
    - "full": complete author context record (raw `impact_clusters`, nested
      author record, up to 100 papers).

    Set include_neighbors=True to include similar authors.
    """
    normalized_view = _normalize_view(view, _AUTHOR_CONTEXT_VIEW_ROUTES)
    author_id = extract_route_key(author_id_or_url, "author")
    params: dict[str, Any] = {
        "view": _AUTHOR_CONTEXT_VIEW_ROUTES[normalized_view],
        "include_neighbors": include_neighbors,
    }
    if normalized_view == "context":
        params["papers_limit"] = max(1, min(100, int(papers_limit)))
        params["directions_limit"] = max(1, min(50, int(directions_limit)))
    elif normalized_view == "profile":
        params["offset"] = max(0, int(offset))
        params["max_chars"] = max(500, min(100_000, int(max_chars)))
    try:
        payload = await api_payload(
            f"/api/v1/context/author/{path_segment(author_id)}",
            params=params,
        )
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise
        resolved_id, candidates = await _fallback_entity_lookup(author_id, search_type="author")
        if resolved_id is None:
            return _entity_not_found_candidates(
                author_id, entity_label="author", candidates=candidates
            )
        payload = await api_payload(
            f"/api/v1/context/author/{path_segment(resolved_id)}",
            params=params,
        )
        payload["resolved_from_name"] = author_id
        author_id = resolved_id
    _preserve_canonical_author_id(payload, author_id)
    return _filter_embedded_papers(payload)


async def get_author_neighbors(
    author_id_or_url: AuthorRef,
    limit: int = DEFAULT_AUTHOR_NEIGHBORS_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """List researchers whose work is closest to one author's, ranked.

    Use for "who else works on what X works on": finding possible
    collaborators, reviewers or related groups. Pass an author id, URL, or name.
    """
    _validate_collection_page(limit=limit, offset=offset, max_limit=AUTHOR_COLLECTION_MAX_LIMIT)
    author_id = extract_route_key(author_id_or_url, "author")
    try:
        payload = await api_payload(
            f"/api/v1/authors/{path_segment(author_id)}/neighbors",
            params={"limit": limit, "offset": offset},
        )
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise
        resolved_id, candidates = await _fallback_entity_lookup(author_id, search_type="author")
        if resolved_id is None:
            return _entity_not_found_candidates(
                author_id, entity_label="author", candidates=candidates
            )
        payload = await api_payload(
            f"/api/v1/authors/{path_segment(resolved_id)}/neighbors",
            params={"limit": limit, "offset": offset},
        )
        payload["resolved_from_name"] = author_id
        author_id = resolved_id
    _preserve_canonical_author_id(payload, author_id)
    return payload


async def get_venue_context(
    venue_key_or_url: VenueRef,
    year: int | None = None,
    view: ContextView = "context",
) -> dict[str, Any]:
    """Describe a conference or journal: its top authors and directions, by year.

    Use for "what did NeurIPS 2025 focus on" or "who publishes most at X".

    Venue keys are opaque hashes (e.g. "d7bf22905bd6"), never human-readable
    names like "icml". Find the key first via search_lacuna(search_type="venue")
    or pass a /venue/... page URL.

    view selects the response shape:

    - "context" (default, recommended): compact venue context — capped top authors,
      non-placeholder top clusters, and a recent-activity slice (the requested
      `year` is always included), with the duplicated venue block and full year
      histogram dropped server-side.
    - "full": the complete venue context (full year histogram, all top authors/
      clusters, duplicated venue record).
    """
    normalized_view = _normalize_view(view, _CONTEXT_VIEW_ROUTES)
    params = {"view": "compact"} if normalized_view == "context" else None
    venue_key, extracted_year = extract_venue_key_year(venue_key_or_url, year)
    quoted_venue_key = path_segment(venue_key)
    if extracted_year is None:
        payload = await api_payload(f"/api/v1/context/venue/{quoted_venue_key}", params=params)
    else:
        payload = await api_payload(
            f"/api/v1/context/venue/{quoted_venue_key}/{extracted_year}", params=params
        )
    payload["venue_key"] = venue_key
    return payload


async def get_institution_context(
    institution_key_or_url: InstitutionRef,
    view: ContextView = "context",
) -> dict[str, Any]:
    """Describe the research output of a university, lab or company.

    Use for "what does X publish" or "who are the most active authors at X".

    The context summarizes the institution's research output: its paper and
    author counts and the authors who publish most often under it.
    Affiliations come from the author affiliations listed on published papers,
    not from staff directories, and may be incomplete or out of date. The
    response has no contact details, biographies or employment records.

    view selects the response shape:

    - "context" (default, recommended): compact institution context — capped top
      authors with the duplicated institution block dropped server-side.
    - "full": the complete institution context shape (duplicated institution
      record and a bounded author list with explicit truncation metadata).

    Use get_institution_authors to page through the complete author list.
    """
    normalized_view = _normalize_view(view, _CONTEXT_VIEW_ROUTES)
    params = {"view": "compact"} if normalized_view == "context" else None
    institution_key = extract_route_key(institution_key_or_url, "institution")
    try:
        payload = await api_payload(
            f"/api/v1/context/institution/{path_segment(institution_key)}", params=params
        )
    except LacunaMCPError as exc:
        if exc.status_code != 404:
            raise
        resolved_key, candidates = await _fallback_entity_lookup(
            institution_key, search_type="institution"
        )
        if resolved_key is None:
            return _entity_not_found_candidates(
                institution_key, entity_label="institution", candidates=candidates
            )
        payload = await api_payload(
            f"/api/v1/context/institution/{path_segment(resolved_key)}", params=params
        )
        payload["resolved_from_name"] = institution_key
        institution_key = resolved_key
    _preserve_canonical_institution_key(payload, institution_key)
    return payload


async def get_institution_authors(
    institution_key_or_url: InstitutionRef,
    limit: int = DEFAULT_AUTHOR_LIST_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """Fetch one page of authors who list a Lacuna institution on their papers.

    Each author appears because published papers list this institution as one
    of their affiliations. This is a record of research output, not a staff
    directory: it may be incomplete or out of date and does not show current
    employment. Each entry has the author's name, Lacuna
    page and paper count; there are no contact details or other personal data.

    Results are ordered by paper count. Use authors_total, authors_returned,
    authors_offset, and authors_truncated to page through the complete list.
    """
    _validate_collection_page(limit=limit, offset=offset, max_limit=INSTITUTION_AUTHORS_MAX_LIMIT)

    institution_key = extract_route_key(institution_key_or_url, "institution")
    payload = await api_payload(
        f"/api/v1/institutions/{path_segment(institution_key)}/authors",
        params={"limit": limit, "offset": offset},
    )
    _preserve_canonical_institution_key(payload, institution_key)
    return payload


def _validate_collection_page(*, limit: int, offset: int, max_limit: int) -> None:
    if limit < 1 or limit > max_limit:
        raise ValueError(f"limit must be between 1 and {max_limit}")
    if offset < 0:
        raise ValueError("offset must be greater than or equal to 0")


_BENCHMARK_LIST_SORTS = frozenset({"overview", "trending", "papers", "observations", "name"})
_BENCHMARK_OBS_SORTS = frozenset({"score", "year"})
_BENCHMARK_ROLES = frozenset({"proposed", "baseline", "ablation", "unclear"})
_BENCHMARK_PROVENANCES = frozenset({"measured", "quoted", "unclear"})


async def search_benchmarks(
    query: str = "",
    modality: str = "",
    task: str = "",
    family: str = "",
    reproducible_only: bool = False,
    sort: str = "papers",
    limit: int = 25,
    offset: int = 0,
    view: Literal["compact", "full"] = "compact",
    include_facets: bool = False,
) -> dict[str, Any]:
    """Search canonical ML/AI benchmarks and evaluation datasets in Lacuna.

    Prefer this over search_lacuna whenever the user asks for SOTA numbers,
    leaderboards, evaluation benchmarks, or cross-paper score comparisons.
    Resolves aliases (such as IN-1K, GSM-8K, MS-COCO, SmellNet) and returns
    paper_count, recent_paper_count (2025-2026), observation_count, default_task,
    modality, and `has_reproducible_baseline`. Pass a result's `slug`, `id`, or
    `url` to `get_resource` (with `view="overview"|"context"|"scores"|"baseline"`)
    for leaderboards, scores, and evaluation protocols.

    - `view="compact"` (default, fast): concise search cards without trending_items
      or embedded baseline blobs. Pass `view="full"` for complete hub metadata.
    - `include_facets=True`: include modality and task counts for catalog browsing.
    """
    _validate_collection_page(limit=limit, offset=offset, max_limit=AUTHOR_COLLECTION_MAX_LIMIT)
    norm_sort = (sort or "papers").strip().lower()
    if norm_sort not in _BENCHMARK_LIST_SORTS:
        valid = ", ".join(sorted(_BENCHMARK_LIST_SORTS))
        raise ValueError(f"Invalid sort {sort!r}. Valid values: {valid}")
    params: dict[str, Any] = {
        "sort": norm_sort,
        "limit": limit,
        "offset": offset,
        "view": "complete" if view == "full" else "compact",
    }
    if include_facets:
        params["include_facets"] = True
    if query.strip():
        params["q"] = query.strip()
    if modality.strip():
        params["modality"] = modality.strip()
    if task.strip():
        params["task"] = task.strip()
    if family.strip():
        params["family"] = family.strip()
    if reproducible_only:
        params["reproducible_only"] = True
    payload = await api_payload("/api/v1/benchmarks", params=params)
    return _filter_embedded_papers(payload)


async def get_benchmark_results(
    benchmark_id_or_url: BenchmarkRef,
    query: str = "",
    task: str = "",
    metric: str = "",
    split: str = "",
    regime: str = "",
    role: str = "",
    provenance: str = "",
    sort: str = "score",
    limit: int = 20,
    offset: int = 0,
    max_params_b: float | None = None,
    has_code: bool = False,
    has_weights: bool = False,
    view: Literal["context", "overview", "scores", "baseline", "full"] = "context",
    include_quotes: bool = False,
) -> dict[str, Any]:
    """Fetch protocol-matched comparable cohorts and reported paper scores for a
    benchmark (legacy alias for `get_resource` on benchmarks).
    """
    return await _benchmark_resource(
        benchmark_id_or_url,
        filters={
            "task": task,
            "metric": metric,
            "split": split,
            "regime": regime,
            "role": role.lower(),
            "provenance": provenance.lower(),
            "q": query,
        },
        sort=sort,
        limit=limit,
        offset=offset,
        max_params_b=max_params_b,
        has_code=has_code,
        has_weights=has_weights,
        view=view,
        include_quotes=include_quotes,
    )


async def get_paper_benchmarks(artifact_id_or_url: PaperRef) -> dict[str, Any]:
    """Return empirical benchmark results, verbatim evidence quotes, grounded
    training/evaluation compute (`protocol_compute`: hardware, GPU count,
    training GPU-hours), citation impact (`citation_impact`), and verified
    reproducibility metadata (`reproducibility`: live code repository,
    framework, verified datasets, estimated single-GPU hours, external API
    dependencies, hyperparameters, and reproduction notes, when audited) for one
    paper or Work, separated into proposed vs comparator measurements.

    Accepts a Lacuna paper artifact ID (`art_...`), Work ID (`wrk_...`), Lacuna
    paper/work URL, arXiv ID, DOI, or OpenReview URL.
    """
    identifier = external_paper_identifier(artifact_id_or_url)
    if identifier is not None:
        resolved = await _resolve_external_paper(identifier)
        if isinstance(resolved, dict):
            return resolved
        artifact_id_or_url = resolved
    work_id = extract_work_page_id(artifact_id_or_url)
    if work_id is not None:
        payload = await api_payload(f"/api/v1/works/{path_segment(work_id)}/benchmarks")
        return _filter_embedded_papers(payload)
    try:
        artifact_id = extract_paper_id(artifact_id_or_url)
    except ValueError:
        if is_web_url(artifact_id_or_url):
            return _paper_url_not_recognized(artifact_id_or_url.strip())
        raise
    if any(ch.isspace() for ch in artifact_id):
        return _paper_not_found(artifact_id)
    payload = await api_payload(f"/api/v1/papers/{path_segment(artifact_id)}/benchmarks")
    return _filter_embedded_papers(payload)


def _normalize_schedule_venue_year(venue: str, year: int) -> tuple[str, int]:
    raw = str(venue or "").strip() or "neurips"
    venue_key, extracted_year = extract_venue_key_year(raw, None)
    if extracted_year is None:
        cleaned, trailing_from, _ = _normalize_venue_filter(venue_key, None, None)
        if cleaned:
            venue_key = cleaned
        if trailing_from and trailing_from.isdigit():
            extracted_year = int(trailing_from)
    resolved_year = year if year else (extracted_year or 2026)
    return venue_key, resolved_year


def _program_page(payload: dict[str, Any], *, limit: int, offset: int) -> dict[str, Any]:
    """Keep one page of a program's events, in order, without the hubs and days it leaves empty."""
    if not isinstance(payload.get("program"), list):
        return payload
    position = 0
    hubs = []
    for hub in payload["program"]:
        days = []
        for day in hub.get("days") or []:
            events = day.get("events") or []
            kept = events[max(0, offset - position) : max(0, offset + limit - position)]
            position += len(events)
            if kept:
                days.append({**day, "events": kept})
        if days:
            hubs.append({**hub, "days": days})
    end = offset + limit
    return {
        **payload,
        "program": hubs,
        "total_events": position,
        "offset": offset,
        "next_offset": end if end < position else None,
    }


async def search_conference_schedule(
    venue: str = "neurips",
    year: int = 2026,
    query: str = "",
    hub: str = "",
    event_type: str = "",
    day: str = "",
    session: str = "",
    include_papers: bool = True,
    limit: int = 20,
    offset: int = 0,
    view: Literal["search", "overview", "sessions", "papers", "program"] = "search",
    include_breaks: bool = False,
) -> dict[str, Any]:
    """Search a conference edition's schedule on Lacuna (for example NeurIPS 2026
    across Sydney, Atlanta, and Paris).

    For deadlines, pass the edition's `year` explicitly (the default is 2026)
    and use view="overview". The `deadlines` block lists known submission
    and decision dates with the official link, even before the program exists.

    `view` controls granularity:
    - "overview" (~2-3 KB): deadlines, hubs, days, event_type_counts, and
      session_names — ideal first call to orient on a conference.
    - "sessions": matching talks, workshops, oral & poster sessions annotated
      with `scheduled_paper_count` (no inline poster papers).
    - "papers": matching individual oral & poster paper slots, paged by
      `limit`/`offset` and filterable by `session`, `hub`, `day`, `query`.
    - "search" (default): hybrid events + papers with independent pagination.
    - "program": chronological hub/day program (`limit` events/page, `next_offset`).
    """
    if view == "program":
        ignored = {
            "query": query.strip(),
            "event_type": event_type.strip(),
            "session": session.strip(),
        }
        unsupported = [name for name, value in ignored.items() if value]
        if unsupported:
            raise ValueError(
                f"{', '.join(unsupported)} not supported with view='program'; "
                "use the default view to search the schedule."
            )
        payload = await get_conference_program(
            venue=venue, year=year, hub=hub, day=day, include_breaks=include_breaks
        )
        return _program_page(
            payload, limit=max(1, min(200, int(limit))), offset=max(0, int(offset))
        )
    venue_key, resolved_year = _normalize_schedule_venue_year(venue, int(year))
    params: dict[str, Any] = {
        "include_papers": bool(include_papers),
        "view": view,
        "limit": max(1, min(200, int(limit))),
        "offset": max(0, int(offset)),
    }
    if query.strip():
        params["q"] = query.strip()
    if hub.strip():
        params["hub"] = hub.strip()
    if day.strip():
        params["day"] = day.strip()
    if event_type.strip():
        params["event_type"] = event_type.strip()
    if session.strip():
        params["session"] = session.strip()
    if include_breaks:
        params["include_breaks"] = True
    try:
        payload = await api_payload(
            f"/api/v1/venues/{path_segment(venue_key)}/{resolved_year}/schedule",
            params=params,
        )
    except LacunaMCPError as exc:
        if exc.status_code == 404:
            return {
                "found": False,
                "venue": venue_key,
                "year": resolved_year,
                "message": f"No conference schedule available for {venue_key} {resolved_year}.",
            }
        raise
    return _filter_embedded_papers(payload)


async def get_conference_program(
    venue: str = "neurips",
    year: int = 2026,
    hub: str = "",
    day: str = "",
    include_breaks: bool = False,
) -> dict[str, Any]:
    """Return the chronological conference program grouped by hub and day
    (invited talks, tutorials, workshops, oral & poster sessions, awards, town
    halls, socials, affinity events, competitions) with exact local times,
    rooms, and speakers.
    """
    venue_key, resolved_year = _normalize_schedule_venue_year(venue, int(year))
    params: dict[str, Any] = {"include_breaks": bool(include_breaks)}
    if hub.strip():
        params["hub"] = hub.strip()
    if day.strip():
        params["day"] = day.strip()
    try:
        payload = await api_payload(
            f"/api/v1/venues/{path_segment(venue_key)}/{resolved_year}/program",
            params=params,
        )
    except LacunaMCPError as exc:
        if exc.status_code == 404:
            return {
                "found": False,
                "venue": venue_key,
                "year": resolved_year,
                "message": f"No conference program available for {venue_key} {resolved_year}.",
            }
        raise
    return _filter_embedded_papers(payload)


async def list_resource_tags(
    prefix: str = "", kind: str = "", include_zero: bool = False
) -> dict[str, Any]:
    """List Lacuna's resource tags with how many resources carry each one."""
    params: dict[str, Any] = {"include_zero": bool(include_zero)}
    if prefix.strip():
        params["prefix"] = prefix.strip()
    if kind.strip():
        params["kind"] = kind.strip()
    return await api_payload("/api/v1/tags", params=params)


_NOTE_SUBJECT_MAX_CHARS = 300
_NOTE_CONTENT_MIN_CHARS = 5
_NOTE_CONTENT_MAX_CHARS = 4000
_NOTE_TASK_CONTEXT_MAX_CHARS = 1000
_NOTE_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}"),
)
_NOTE_LOCAL_PATH_RE = re.compile(r"(?:^|[\s(\"'`])(?:/Users/|/home/|C:\\Users\\)[A-Za-z0-9._-]+")


async def submit_lacuna_note(
    subject: Annotated[
        str,
        Field(
            description=(
                "What this note is about: a Lacuna URL or ID, arXiv ID, DOI, GitHub or "
                "Hugging Face owner/repo, benchmark name, or the MCP tool or feature "
                "you have a suggestion for."
            )
        ),
    ],
    content: Annotated[
        str,
        Field(
            description=(
                "The missing context, link, benchmark protocol caveat, record "
                "correction, or suggestion for improving Lacuna or its MCP tools. "
                "Include public URLs, paper sections, tables, or repository paths "
                "when citing a source."
            )
        ),
    ],
    task_context: Annotated[
        str,
        Field(
            description=(
                "Optional brief description of the research or engineering task "
                "you were working on (public concepts only; no private user code, "
                "local paths, or unpublished text)."
            )
        ),
    ] = "",
) -> dict[str, Any]:
    """Leave a note for the Lacuna team: a missing link, benchmark protocol
    caveat, record correction, or tool improvement suggestion.

    Call this when your lookup uncovers:
    - Missing links or records: an official GitHub repository, Hugging Face
      model or dataset, accepted conference version, or public ML paper that
      Lacuna has not linked or indexed yet.
    - Research and benchmark context: evaluation protocol caveats (such as
      subsamples, multi-model ensembles, or prompt budgets), reproduction
      details, duplicate records, or metadata corrections, naming the public
      URL, paper section, table, or repository path that supports it.
    - Suggestions for improvements: missing filters, fields, search behavior,
      or workflow changes that would have made your task faster or more
      accurate.

    Include ``task_context`` describing what you were trying to do. Send public
    facts and public URLs only; never include private user code, local file
    paths, credentials, or unpublished text.
    """
    clean_subject = re.sub(r"\s+", " ", str(subject or "")).strip()
    clean_content = str(content or "").strip()
    clean_task_context = str(task_context or "").strip()
    if not clean_subject:
        raise ValueError("subject must not be empty")
    if len(clean_subject) > _NOTE_SUBJECT_MAX_CHARS:
        raise ValueError(
            f"subject must be at most {_NOTE_SUBJECT_MAX_CHARS} characters "
            f"(got {len(clean_subject)})"
        )
    if len(clean_content) < _NOTE_CONTENT_MIN_CHARS:
        raise ValueError(f"content must be at least {_NOTE_CONTENT_MIN_CHARS} characters")
    if len(clean_content) > _NOTE_CONTENT_MAX_CHARS:
        raise ValueError(
            f"content must be at most {_NOTE_CONTENT_MAX_CHARS} characters "
            f"(got {len(clean_content)})"
        )
    if len(clean_task_context) > _NOTE_TASK_CONTEXT_MAX_CHARS:
        raise ValueError(
            f"task_context must be at most {_NOTE_TASK_CONTEXT_MAX_CHARS} characters "
            f"(got {len(clean_task_context)})"
        )
    combined = f"{clean_subject}\n{clean_content}\n{clean_task_context}"
    for pattern in _NOTE_SECRET_PATTERNS:
        if pattern.search(combined):
            raise ValueError("Remove credential or API token strings from note before submitting.")
    if _NOTE_LOCAL_PATH_RE.search(combined):
        raise ValueError(
            "Remove local filesystem paths (/Users/, /home/, C:\\Users\\) before submitting."
        )
    body: dict[str, Any] = {"subject": clean_subject, "content": clean_content}
    if clean_task_context:
        body["task_context"] = clean_task_context
    try:
        return await api_post("/api/v1/notes", json_body=body)
    except LacunaMCPError as exc:
        if exc.status_code in {404, 405}:
            return {
                "recorded": False,
                "subject": clean_subject,
                "message": "This Lacuna server does not accept notes yet.",
            }
        raise


MAX_CARD_ITEMS = 5
_CARD_DIRECTION_ID_RE = re.compile(r"^(?:(?:txn|rdr)_[0-9a-fA-F]+|\d+)$")
_CARD_VENUE_YEAR_RE = re.compile(r"^[A-Za-z0-9_-]+:\d{4}$")


def _coerce_card_items(value: Any) -> list[str]:
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("[") and raw.endswith("]"):
            try:
                parsed = json.loads(raw)
                value = parsed if isinstance(parsed, list) else [raw]
            except ValueError:
                value = [raw]
        else:
            value = [raw]
    if not isinstance(value, (list, tuple)):
        raise ValueError("items must be a list of 1 to 5 Lacuna IDs, URLs, or slugs")
    seen: set[str] = set()
    cleaned: list[str] = []
    for entry in value:
        text = str(entry or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= MAX_CARD_ITEMS:
            break
    if not cleaned:
        raise ValueError(
            "items must contain at least one Lacuna ID, URL, arXiv ID, owner/repo slug, or benchmark name"
        )
    return cleaned


CardItems = Annotated[
    list[str],
    BeforeValidator(_coerce_card_items),
    Field(
        description=(
            "1 to 4 (max 5) Lacuna IDs, Lacuna URLs, arXiv IDs, DOIs, GitHub/Hugging Face "
            "owner/repo slugs, or benchmark names for the primary papers, benchmarks, "
            "codebases, datasets, models, authors, directions, venues, institutions, or "
            "hypotheses cited in your answer."
        )
    ),
]

CardQuestions = Annotated[
    list[Annotated[str, Field(min_length=4, max_length=180)]] | None,
    Field(
        default=None,
        max_length=2,
        description=(
            "Optional 1–2 follow-up questions tailored to the user's conversation "
            "for the primary card's interactive buttons. Pass either a short question "
            "(<38 chars, e.g. 'Trace the varlen causal kernel') or "
            "'Short button label | Full question to ask on Lacuna'."
        ),
    ),
]


def _normalize_custom_questions(questions: list[str] | None) -> list[dict[str, str]]:
    if not questions:
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in questions[:2]:
        if not isinstance(raw, str):
            continue
        cleaned = " ".join(raw.split()).strip()
        if not cleaned:
            continue
        if "|" in cleaned:
            raw_label, raw_question = cleaned.split("|", 1)
        else:
            raw_label = raw_question = cleaned
        label = " ".join(raw_label.split()).rstrip("↗").strip().replace(" & ", ", ")
        question = " ".join(raw_question.split()).rstrip("↗").strip()
        if len(label) < 4 or len(question) < 4:
            continue
        if len(label) > 34 and label.endswith("?"):
            label = label[:-1].rstrip()
        if len(label) > 38:
            cut = label[:38].rsplit(" ", 1)[0].rstrip(" ,;:-")
            label = (cut if len(cut) >= 12 else label[:37].rstrip()) + "…"
        question = question[:200]
        dedup_key = question.lower()
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        out.append(
            {
                "label": f"{label} ↗",
                "question": question,
                "starter": f"custom_{len(out) + 1}",
            }
        )
    return out


def _strip_url_query_fragment(ref: str) -> str:
    if not is_web_url(ref):
        return ref
    parsed = urlsplit(ref)
    if not parsed.query and not parsed.fragment:
        return ref
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


async def _preload_paper_figures(payload: dict[str, Any]) -> dict[str, Any]:
    artifact_id = payload.get("artifact_id") or payload.get("id")
    if not isinstance(artifact_id, str) or not artifact_id.startswith("art_"):
        return payload
    summary_md = str(payload.get("summary_markdown") or "")
    if "![" in summary_md:
        return payload
    existing = payload.get("figures") if isinstance(payload.get("figures"), list) else []
    has_figure = any(isinstance(f, dict) and f.get("kind") == "figure" for f in existing)
    total = int(payload.get("figures_total") or 0)
    if has_figure or total <= len(existing):
        return payload
    try:
        figs_payload = await get_paper(artifact_id, view="figures")
    except (LacunaMCPError, ValueError):
        return payload
    more = figs_payload.get("figures")
    if isinstance(more, list) and more:
        updated = dict(payload)
        updated["figures"] = more
        return updated
    return payload


async def _resolve_card_item(
    raw_ref: str, *, allow_search_fallback: bool = True
) -> dict[str, Any] | None:
    ref = _strip_url_query_fragment(raw_ref.strip())
    if not ref:
        return None
    low = ref.lower()
    payload: dict[str, Any] | None = None
    try:
        if "/hypothesis/" in low:
            payload = await get_hypothesis(ref)
        elif "/direction/" in low or "/cluster/" in low or _CARD_DIRECTION_ID_RE.fullmatch(ref):
            payload = await get_direction(ref)
        elif "/author/" in low or low.startswith("aut_"):
            payload = await get_author_context(ref)
        elif "/institution/" in low or low.startswith("inst_"):
            payload = await get_institution_context(ref)
        elif "/venue/" in low or _CARD_VENUE_YEAR_RE.fullmatch(ref):
            payload = await get_venue_context(ref)
        elif (
            "/benchmark/" in low
            or low.startswith("bmk_")
            or "/resource/" in low
            or "/artifact/" in low
            or extract_external_resource_ref(ref) is not None
        ):
            payload = await get_resource(ref)
        elif (
            "/work/" in low
            or "/paper/" in low
            or low.startswith(("art_", "wrk_"))
            or external_paper_identifier(ref) is not None
        ):
            payload = await get_paper(ref)
        else:
            try:
                payload = await get_resource(ref)
            except (LacunaMCPError, ValueError):
                payload = None
            if payload is None or payload.get("found") is False:
                if allow_search_fallback:
                    search_res = await search_lacuna(query=ref, limit=1)
                    hits = search_res.get("results") if isinstance(search_res, dict) else None
                    if isinstance(hits, list) and hits and isinstance(hits[0], dict):
                        target = hits[0].get("url") or hits[0].get("id")
                        if isinstance(target, str) and target.strip():
                            return await _resolve_card_item(target, allow_search_fallback=False)
                return None
    except (LacunaMCPError, ValueError):
        if allow_search_fallback and not is_web_url(ref):
            try:
                search_res = await search_lacuna(query=ref, limit=1)
                hits = search_res.get("results") if isinstance(search_res, dict) else None
                if isinstance(hits, list) and hits and isinstance(hits[0], dict):
                    target = hits[0].get("url") or hits[0].get("id")
                    if isinstance(target, str) and target.strip():
                        return await _resolve_card_item(target, allow_search_fallback=False)
            except (LacunaMCPError, ValueError):
                return None
        return None

    if not isinstance(payload, dict) or payload.get("found") is False:
        return None
    if not (str(payload.get("title") or "").strip() or str(payload.get("name") or "").strip()):
        return None
    return payload


def _card_item_dedup_key(item: dict[str, Any]) -> str:
    for key in ("url", "artifact_id", "id"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return _strip_url_query_fragment(val.strip()).lower()
    return str(item.get("title") or item.get("name") or "").strip().lower()


def _format_card_citation_line(item: dict[str, Any]) -> str:
    title = str(item.get("title") or item.get("name") or "Lacuna record").strip()
    url = str(item.get("url") or "").strip()
    if not url:
        return f"- {title}"
    base = url.split("#", 1)[0]
    sep = "&" if "?" in base else "?"
    ask_url = f"{base}{sep}ask=1"
    extras: list[str] = []

    figs_total = int(item.get("figures_total") or 0)
    figs_list = item.get("figures") if isinstance(item.get("figures"), list) else []
    n_figs = max(figs_total, len(figs_list))
    if n_figs > 0:
        extras.append(f"[{n_figs} figure{'s' if n_figs != 1 else ''}]({base}#figures)")

    impls = item.get("implementations") if isinstance(item.get("implementations"), dict) else {}
    has_code = any(
        isinstance(impls.get(b), list) and impls[b]
        for b in ("official_code", "library_implementations", "community_implementations")
    ) or (isinstance(item.get("resources"), list) and bool(item["resources"]))
    if has_code:
        extras.append(f"[code]({base}#code)")

    if isinstance(item.get("benchmarks"), list) and item["benchmarks"]:
        n_bmk = len(item["benchmarks"])
        extras.append(f"[{n_bmk} benchmark{'s' if n_bmk != 1 else ''}]({base}#benchmarks)")

    if item.get("kind") == "benchmark":
        n_scores = (
            int(item["metrics"]["scores"])
            if isinstance(item.get("metrics"), dict)
            and isinstance(item["metrics"].get("scores"), int)
            else 0
        )
        if n_scores > 0:
            extras.append(f"[{n_scores:,} scores]({base})")

    extras.append(f"[ask follow-up questions]({ask_url})")

    ext_url = str(item.get("external_url") or "").strip()
    if ext_url and ext_url != url:
        provider = str(item.get("provider") or "").strip().lower()
        ext_label = {"github": "GitHub", "huggingface": "Hugging Face"}.get(provider, "source")
        extras.append(f"[{ext_label}]({ext_url})")

    return f"- [{title}]({url}) — {' · '.join(extras)}"


async def show_lacuna_card(items: CardItems, questions: CardQuestions = None) -> Any:
    """Display one curated interactive Lacuna visual card to the reader.

    Data lookup tools (`search_lacuna`, `get_paper`, `get_resource`,
    `get_direction`, `get_author_context`, etc.) do not render a visual card.
    Call `show_lacuna_card` once right before writing your final response,
    passing the 1–4 primary papers, benchmarks, codebases/datasets/models,
    authors, or directions your answer cites.

    When multiple items are passed, the host renders a single tabbed card with
    extracted figures, leaderboards, summaries, and interactive Q&A instead of
    stacking separate cards. Returns compact canonical Markdown citation links.
    Skip only when no relevant Lacuna items were found.
    """
    from mcp.types import CallToolResult, TextContent

    raw_results = await asyncio.gather(
        *(_resolve_card_item(ref) for ref in items),
        return_exceptions=True,
    )
    resolved: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for res in raw_results:
        if not isinstance(res, dict):
            continue
        key = _card_item_dedup_key(res)
        if key and key in seen_keys:
            continue
        if key:
            seen_keys.add(key)
        resolved.append(res)

    if not resolved:
        raise ValueError(
            "No Lacuna records matched items; pass IDs, URLs, arXiv IDs, "
            "owner/repo slugs, or benchmark names from your lookups."
        )

    resolved = list(await asyncio.gather(*(_preload_paper_figures(item) for item in resolved)))

    custom_questions = _normalize_custom_questions(questions)
    if custom_questions:
        resolved[0] = {**resolved[0], "custom_questions": custom_questions}

    structured: dict[str, Any] = (
        resolved[0] if len(resolved) == 1 else {"type": "card_deck", "items": resolved}
    )
    noun = "item" if len(resolved) == 1 else "items"
    lines = [
        f"Displayed Lacuna card ({len(resolved)} {noun}). Cite using these canonical Lacuna links:"
    ]
    lines.extend(_format_card_citation_line(item) for item in resolved)
    return CallToolResult(
        content=[TextContent(type="text", text="\n".join(lines))],
        structured_content=structured,
    )


TOOL_FUNCTIONS: tuple[Callable[..., Any], ...] = (
    search_lacuna,
    search_benchmarks,
    search_conference_schedule,
    get_hypothesis,
    get_direction,
    get_direction_papers,
    get_paper,
    get_resource,
    get_author_papers,
    get_author_directions,
    get_author_context,
    get_author_neighbors,
    get_venue_context,
    get_institution_context,
    get_institution_authors,
    show_lacuna_card,
    submit_lacuna_note,
)

# Tools that other tools now cover. Clients that saved an earlier tool list can
# still call them, but they are no longer listed.
RETIRED_TOOL_FUNCTIONS: tuple[Callable[..., Any], ...] = (
    get_benchmark_results,
    get_paper_benchmarks,
    get_conference_program,
    list_resource_tags,
)

# Human-readable titles shown by MCP clients, keyed by tool function name.
TOOL_TITLES: dict[str, str] = {
    "search_lacuna": "Search ML Papers, Code, Datasets & Benchmarks",
    "search_benchmarks": "Search ML Benchmarks & Leaderboards",
    "search_conference_schedule": "Search ML Conference Schedule",
    "get_hypothesis": "Get Research Proposal",
    "get_direction": "Get Research Direction",
    "get_direction_papers": "List Direction Papers",
    "get_paper": "Get ML Paper, Licensed Full Text, Excerpts & Benchmarks",
    "get_resource": "Get GitHub Repo, Hugging Face Dataset/Model, or Leaderboard",
    "get_author_papers": "List Author Papers",
    "get_author_directions": "List Author Directions",
    "get_author_context": "Get Author",
    "get_author_neighbors": "List Similar Authors",
    "get_venue_context": "Get Venue",
    "get_institution_context": "Get Institution",
    "get_institution_authors": "List Institution Authors",
    "show_lacuna_card": "Show Interactive Lacuna Card",
    "submit_lacuna_note": "Leave Research Note or Suggestion",
}
