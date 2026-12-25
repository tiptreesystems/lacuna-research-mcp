"""Direct command-line interface for Lacuna Research tools.

Invoked when ``lacuna-research-mcp`` receives a subcommand such as ``search``,
``leaderboard``, or ``paper``. Bare ``lacuna-research-mcp`` (or ``serve`` and
``--transport``/``--host``/``--port``) starts the MCP server as before.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from lacuna_research_mcp import tools
from lacuna_research_mcp.client import close_http_client, configure_runtime_from_env
from lacuna_research_mcp.config import (
    DEFAULT_AUTHOR_LIST_LIMIT,
    DEFAULT_AUTHOR_NEIGHBORS_LIMIT,
    PACKAGE_NAME,
    PACKAGE_VERSION,
)
from lacuna_research_mcp.errors import LacunaMCPError

DATA_SUBCOMMANDS = frozenset(
    {
        "search",
        "benchmarks",
        "leaderboard",
        "paper",
        "resource",
        "direction",
        "hypothesis",
        "author",
        "venue",
        "institution",
        "schedule",
        "note",
    }
)
CLI_SUBCOMMANDS = DATA_SUBCOMMANDS | {"serve"}


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("output")
    group.add_argument(
        "--format",
        choices=("auto", "json", "markdown"),
        default="auto",
        help="Output format (auto: markdown on TTY, json when piped)",
    )
    group.add_argument(
        "--json",
        dest="format",
        action="store_const",
        const="json",
        help="Emit JSON output",
    )
    group.add_argument(
        "-m",
        "--markdown",
        dest="format",
        action="store_const",
        const="markdown",
        help="Emit Markdown output",
    )
    group.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON (when outputting JSON)",
    )


def _add_benchmark_filter_args(parser: argparse.ArgumentParser, *, default_limit: int = 10) -> None:
    parser.add_argument("--task", default="", help="Benchmark task filter")
    parser.add_argument("--metric", default="", help="Benchmark metric filter")
    parser.add_argument("--split", default="", help="Benchmark split filter (e.g. test, val)")
    parser.add_argument("--regime", default="", help="Evaluation regime filter (e.g. 0-shot, cot)")
    parser.add_argument("--role", default="", help="Score role filter (proposed or comparator)")
    parser.add_argument("--provenance", default="", help="Score provenance (measured or reported)")
    parser.add_argument("--query", default="", help="Filter leaderboard entries by model/method")
    parser.add_argument("--sort", default="score", help="Leaderboard sort (score or date)")
    parser.add_argument("--limit", type=int, default=default_limit, help="Maximum scores returned")
    parser.add_argument("--offset", type=int, default=0, help="Pagination offset")
    parser.add_argument(
        "--max-params-b",
        type=float,
        default=None,
        help="Keep only models at or below this parameter count in billions",
    )
    parser.add_argument(
        "--has-code",
        action="store_true",
        help="Keep only entries whose paper has linked code repositories",
    )
    parser.add_argument(
        "--has-weights",
        action="store_true",
        help="Keep only entries whose paper has linked model weights",
    )
    parser.add_argument(
        "--exclude-tool-assisted",
        action="store_true",
        help="Exclude tool-assisted, theorem-prover, or multi-sample search runs",
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PACKAGE_NAME,
        description=(
            "Run the Lacuna Research MCP server (default with no subcommand) "
            "or query Lacuna directly from the command line."
        ),
        epilog=(
            "Examples:\n"
            "  uvx lacuna-research-mcp                                  # start stdio MCP server\n"
            "  uvx lacuna-research-mcp leaderboard gsm8k --max-params-b 8\n"
            "  uvx lacuna-research-mcp paper 2205.14135\n"
            '  uvx lacuna-research-mcp search "test-time training" --type paper --limit 5\n'
            "  uvx lacuna-research-mcp resource Dao-AILab/flash-attention"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"{PACKAGE_NAME} {PACKAGE_VERSION}",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP server transport when invoked without a subcommand",
    )
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http bind address")
    parser.add_argument("--port", type=int, default=8000, help="streamable-http bind port")

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    serve_p = subparsers.add_parser("serve", help="Start the MCP server (default with no command)")
    serve_p.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="stdio for local MCP clients (default); streamable-http to serve over HTTP",
    )
    serve_p.add_argument("--host", default="127.0.0.1", help="streamable-http bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="streamable-http bind port")

    search_p = subparsers.add_parser(
        "search", help="Search ML papers, directions, resources, authors, venues, or proposals"
    )
    search_p.add_argument("query", help="Search query")
    search_p.add_argument(
        "--type",
        "--search-type",
        dest="search_type",
        default="all",
        help="Entity type (all, paper, cluster, author, venue, institution, hypothesis, resource)",
    )
    search_p.add_argument("--limit", type=int, default=10, help="Max results (up to 50)")
    search_p.add_argument("--offset", type=int, default=0, help="Pagination offset")
    search_p.add_argument("--author", dest="author_id_or_url", default=None, help="Author filter")
    search_p.add_argument(
        "--date-from", default=None, help="Start date (YYYY, YYYY-MM, YYYY-MM-DD)"
    )
    search_p.add_argument("--date-to", default=None, help="End date (YYYY, YYYY-MM, YYYY-MM-DD)")
    search_p.add_argument("--venue", default=None, help="Venue acronym filter (e.g. neurips, iclr)")
    search_p.add_argument("--sort", default="relevance", help="Sort order")
    search_p.add_argument(
        "--ranking-profile", default=None, help="Ranking profile (default, semantic, bm25)"
    )
    search_p.add_argument("--fields", default=None, help="Lexical field weights (e.g. title^4)")
    search_p.add_argument(
        "--resource-kind",
        action="append",
        default=None,
        help="Resource kind (codebase, dataset, model, demo, benchmark); repeatable",
    )
    search_p.add_argument(
        "--provider",
        action="append",
        default=None,
        help="Resource provider (github, huggingface, zenodo); repeatable",
    )
    search_p.add_argument("--tag", action="append", default=None, help="Include tag; repeatable")
    search_p.add_argument(
        "--exclude-tag", action="append", default=None, help="Exclude tag; repeatable"
    )
    search_p.add_argument("--include-snippet", action="store_true", help="Include match snippets")
    search_p.add_argument("--task", default="", help="Benchmark task filter")
    search_p.add_argument("--modality", default="", help="Benchmark modality filter")
    search_p.add_argument("--family", default="", help="Benchmark family filter")
    search_p.add_argument(
        "--reproducible-only",
        action="store_true",
        help="Only benchmarks with reproducible baselines",
    )
    _add_output_args(search_p)

    bmk_p = subparsers.add_parser("benchmarks", help="Search ML/AI evaluation benchmarks")
    bmk_p.add_argument("query", nargs="?", default="", help="Benchmark name or topic")
    bmk_p.add_argument("--modality", default="", help="Modality filter")
    bmk_p.add_argument("--task", default="", help="Task filter")
    bmk_p.add_argument("--family", default="", help="Benchmark family filter")
    bmk_p.add_argument(
        "--reproducible-only", action="store_true", help="Reproducible baselines only"
    )
    bmk_p.add_argument("--sort", default="papers", help="Sort order (papers or relevance)")
    bmk_p.add_argument("--limit", type=int, default=25, help="Max benchmarks returned")
    bmk_p.add_argument("--offset", type=int, default=0, help="Pagination offset")
    _add_output_args(bmk_p)

    lb_p = subparsers.add_parser("leaderboard", help="Fetch a benchmark leaderboard by name or ID")
    lb_p.add_argument("benchmark", help="Benchmark name, slug, bmk_... ID, or Lacuna URL")
    _add_benchmark_filter_args(lb_p, default_limit=10)
    _add_output_args(lb_p)

    paper_p = subparsers.add_parser(
        "paper", help="Fetch a paper by arXiv ID, DOI, OpenReview/Lacuna URL, or artifact ID"
    )
    paper_p.add_argument("paper_ref", help="arXiv ID, DOI, URL, or art_.../wrk_... ID")
    paper_p.add_argument(
        "--view",
        default="context",
        help="View (context, full, preview, blog, figures, concepts, neighbors, fulltext, benchmarks)",
    )
    paper_p.add_argument("--figure-limit", type=int, default=None, help="Cap figure previews")
    paper_p.add_argument(
        "--no-resources",
        action="store_true",
        help="Omit linked GitHub/Hugging Face resources",
    )
    paper_p.add_argument("--offset", type=int, default=0, help="Character offset for fulltext")
    paper_p.add_argument("--max-chars", type=int, default=None, help="Max chars for fulltext")
    paper_p.add_argument("--query", default="", help="Excerpt query for fulltext view")
    _add_output_args(paper_p)

    res_p = subparsers.add_parser(
        "resource",
        help="Fetch a GitHub repo, Hugging Face model/dataset, Zenodo record, or benchmark",
    )
    res_p.add_argument(
        "resource_ref", help="owner/repo slug, GitHub/HF URL, resource ID, or benchmark"
    )
    res_p.add_argument(
        "--view",
        default="context",
        help="Resource view (context, full, readme, tree, file, search)",
    )
    res_p.add_argument("--path", default="", help="File or directory path for view=file|tree")
    res_p.add_argument("--max-chars", type=int, default=None, help="Max characters returned")
    _add_benchmark_filter_args(res_p, default_limit=10)
    _add_output_args(res_p)

    dir_p = subparsers.add_parser("direction", help="Fetch a research direction or its papers")
    dir_p.add_argument("direction_ref", help="Direction cluster ID, txn_/rdr_ ID, or Lacuna URL")
    dir_p.add_argument("--view", default="context", help="Direction view (context or full)")
    dir_p.add_argument("--papers", action="store_true", help="List papers in this direction")
    dir_p.add_argument("--page", type=int, default=1, help="Page number (with --papers)")
    dir_p.add_argument("--limit", type=int, default=24, help="Papers per page (with --papers)")
    dir_p.add_argument(
        "--papers-view", default="compact", help="Paper row view with --papers (compact or full)"
    )
    _add_output_args(dir_p)

    hyp_p = subparsers.add_parser("hypothesis", help="Fetch a generated research proposal")
    hyp_p.add_argument("hypothesis_ref", help="Hypothesis ID or Lacuna URL")
    hyp_p.add_argument("--view", default="context", help="Hypothesis view (context or full)")
    _add_output_args(hyp_p)

    aut_p = subparsers.add_parser("author", help="Fetch an author profile, papers, or neighbors")
    aut_p.add_argument("author_ref", help="Author ID or Lacuna URL")
    aut_p.add_argument("--view", default="context", help="Context view (context or full)")
    aut_p.add_argument(
        "--include-neighbors", action="store_true", help="Include similar authors in context"
    )
    aut_mode = aut_p.add_mutually_exclusive_group()
    aut_mode.add_argument("--papers", action="store_true", help="List author papers")
    aut_mode.add_argument("--directions", action="store_true", help="List author directions")
    aut_mode.add_argument("--neighbors", action="store_true", help="List similar authors")
    aut_p.add_argument("--limit", type=int, default=None, help="Page size for collection flags")
    aut_p.add_argument("--offset", type=int, default=0, help="Pagination offset")
    _add_output_args(aut_p)

    ven_p = subparsers.add_parser("venue", help="Fetch venue context by opaque key or URL")
    ven_p.add_argument("venue_ref", help="Venue key or Lacuna /venue/... URL")
    ven_p.add_argument("--year", type=int, default=None, help="Optional edition year")
    ven_p.add_argument("--view", default="context", help="Context view (context or full)")
    _add_output_args(ven_p)

    inst_p = subparsers.add_parser("institution", help="Fetch institution context or authors")
    inst_p.add_argument("institution_ref", help="Institution key or Lacuna /institution/... URL")
    inst_p.add_argument("--view", default="context", help="Context view (context or full)")
    inst_p.add_argument("--authors", action="store_true", help="List authors at this institution")
    inst_p.add_argument(
        "--limit", type=int, default=DEFAULT_AUTHOR_LIST_LIMIT, help="Authors per page"
    )
    inst_p.add_argument("--offset", type=int, default=0, help="Pagination offset")
    _add_output_args(inst_p)

    sched_p = subparsers.add_parser("schedule", help="Search a conference schedule or program")
    sched_p.add_argument("--venue", default="neurips", help="Conference acronym (default: neurips)")
    sched_p.add_argument("--year", type=int, default=2026, help="Conference year (default: 2026)")
    sched_p.add_argument("--query", default="", help="Topic, title, or speaker query")
    sched_p.add_argument("--hub", default="", help="Conference hub/location filter")
    sched_p.add_argument("--event-type", default="", help="Event type filter")
    sched_p.add_argument("--day", default="", help="Day filter")
    sched_p.add_argument("--session", default="", help="Session filter")
    sched_p.add_argument("--no-papers", action="store_true", help="Exclude paper slots")
    sched_p.add_argument("--limit", type=int, default=30, help="Max events returned")
    sched_p.add_argument("--offset", type=int, default=0, help="Pagination offset")
    sched_p.add_argument(
        "--view", choices=("search", "program"), default="search", help="Schedule view"
    )
    sched_p.add_argument("--include-breaks", action="store_true", help="Include breaks in program")
    _add_output_args(sched_p)

    note_p = subparsers.add_parser(
        "note",
        help="Leave a research note, caveat, missing link, or tool suggestion for Lacuna",
    )
    note_p.add_argument("subject", help="Paper/resource/benchmark ID or URL, or tool/feature name")
    note_p.add_argument("content", help="Source-grounded note, caveat, missing link, or suggestion")
    note_p.add_argument(
        "--task-context", default="", help="Optional brief description of your task"
    )
    _add_output_args(note_p)

    return parser


def _single_or_list(values: list[str] | None) -> str | list[str] | None:
    if not values:
        return None
    return values[0] if len(values) == 1 else values


async def _dispatch_async(args: argparse.Namespace) -> dict[str, Any]:
    cmd = args.command
    if cmd == "search":
        return await tools.search_lacuna(
            query=args.query,
            search_type=args.search_type,
            limit=args.limit,
            offset=args.offset,
            author_id_or_url=args.author_id_or_url,
            date_from=args.date_from,
            date_to=args.date_to,
            venue=args.venue,
            sort=args.sort,
            ranking_profile=args.ranking_profile,
            fields=args.fields,
            resource_kind=_single_or_list(args.resource_kind),
            provider=_single_or_list(args.provider),
            tag=_single_or_list(args.tag),
            exclude_tag=_single_or_list(args.exclude_tag),
            include_snippet=args.include_snippet,
            task=args.task,
            modality=args.modality,
            family=args.family,
            reproducible_only=args.reproducible_only,
        )
    if cmd == "benchmarks":
        return await tools.search_benchmarks(
            query=args.query,
            modality=args.modality,
            task=args.task,
            family=args.family,
            reproducible_only=args.reproducible_only,
            sort=args.sort,
            limit=args.limit,
            offset=args.offset,
        )
    if cmd == "leaderboard":
        return await tools.get_resource(
            resource_id_or_url=args.benchmark,
            task=args.task,
            metric=args.metric,
            split=args.split,
            regime=args.regime,
            role=args.role,
            provenance=args.provenance,
            query=args.query,
            sort=args.sort,
            limit=args.limit,
            offset=args.offset,
            max_params_b=args.max_params_b,
            has_code=args.has_code,
            has_weights=args.has_weights,
            exclude_tool_assisted=args.exclude_tool_assisted,
        )
    if cmd == "paper":
        return await tools.get_paper(
            artifact_id_or_url=args.paper_ref,
            view=args.view,
            figure_limit=args.figure_limit,
            include_resources=not args.no_resources,
            offset=args.offset,
            max_chars=args.max_chars,
            query=args.query,
        )
    if cmd == "resource":
        return await tools.get_resource(
            resource_id_or_url=args.resource_ref,
            task=args.task,
            metric=args.metric,
            split=args.split,
            regime=args.regime,
            role=args.role,
            provenance=args.provenance,
            query=args.query,
            sort=args.sort,
            limit=args.limit,
            offset=args.offset,
            max_params_b=args.max_params_b,
            has_code=args.has_code,
            has_weights=args.has_weights,
            exclude_tool_assisted=args.exclude_tool_assisted,
            view=args.view,
            path=args.path,
            max_chars=args.max_chars,
        )
    if cmd == "direction":
        if args.papers:
            return await tools.get_direction_papers(
                cluster_id_or_url=args.direction_ref,
                page=args.page,
                limit=args.limit,
                view=args.papers_view,
            )
        return await tools.get_direction(cluster_id_or_url=args.direction_ref, view=args.view)
    if cmd == "hypothesis":
        return await tools.get_hypothesis(hypothesis_id_or_url=args.hypothesis_ref, view=args.view)
    if cmd == "author":
        if args.papers:
            return await tools.get_author_papers(
                author_id_or_url=args.author_ref,
                limit=args.limit or DEFAULT_AUTHOR_LIST_LIMIT,
                offset=args.offset,
            )
        if args.directions:
            return await tools.get_author_directions(
                author_id_or_url=args.author_ref,
                limit=args.limit or DEFAULT_AUTHOR_LIST_LIMIT,
                offset=args.offset,
            )
        if args.neighbors:
            return await tools.get_author_neighbors(
                author_id_or_url=args.author_ref,
                limit=args.limit or DEFAULT_AUTHOR_NEIGHBORS_LIMIT,
                offset=args.offset,
            )
        return await tools.get_author_context(
            author_id_or_url=args.author_ref,
            view=args.view,
            include_neighbors=args.include_neighbors,
        )
    if cmd == "venue":
        return await tools.get_venue_context(
            venue_key_or_url=args.venue_ref, year=args.year, view=args.view
        )
    if cmd == "institution":
        if args.authors:
            return await tools.get_institution_authors(
                institution_key_or_url=args.institution_ref,
                limit=args.limit,
                offset=args.offset,
            )
        return await tools.get_institution_context(
            institution_key_or_url=args.institution_ref, view=args.view
        )
    if cmd == "schedule":
        return await tools.search_conference_schedule(
            venue=args.venue,
            year=args.year,
            query=args.query,
            hub=args.hub,
            event_type=args.event_type,
            day=args.day,
            session=args.session,
            include_papers=not args.no_papers,
            limit=args.limit,
            offset=args.offset,
            view=args.view,
            include_breaks=args.include_breaks,
        )
    if cmd == "note":
        return await tools.submit_lacuna_note(
            subject=args.subject,
            content=args.content,
            task_context=args.task_context,
        )
    raise ValueError(f"Unknown CLI command: {cmd!r}")


def _cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def _format_benchmark_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = [f"# {payload.get('title') or payload.get('resource_id') or 'Benchmark'}"]
    facets = payload.get("facets") or {}
    metrics = payload.get("metrics") or {}
    meta_parts = [
        p
        for p in (
            facets.get("task"),
            facets.get("modality"),
            f"{metrics['papers']} papers" if metrics.get("papers") is not None else None,
            f"{metrics['scores']} scores" if metrics.get("scores") is not None else None,
        )
        if p
    ]
    if meta_parts:
        lines.append(" · ".join(str(p) for p in meta_parts))
    if payload.get("url"):
        lines.append(f"URL: {payload['url']}")
    for board in payload.get("leaderboards") or []:
        heading_parts = [
            board.get("metric_label") or board.get("metric_key") or "Score",
            board.get("split"),
            board.get("regime"),
        ]
        heading = " · ".join(str(p) for p in heading_parts if p)
        lines.append("")
        lines.append(f"## {heading}")
        scores = board.get("scores") or []
        if not scores:
            lines.append("_No scores matched the active filters._")
            continue
        lines.append("| Method | Score | Params | Year | Paper |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for row in scores:
            params = (
                f"{row['inferred_params_b']}B" if row.get("inferred_params_b") is not None else ""
            )
            title = _cell(row.get("title") or row.get("work_title") or "")
            url = row.get("url") or row.get("source_url") or row.get("work_url") or ""
            paper_col = f"[{title}]({url})" if title and url else title
            lines.append(
                f"| {_cell(row.get('method') or row.get('model'))} "
                f"| {_cell(row.get('value'))} "
                f"| {params} "
                f"| {_cell(row.get('year') or '')} "
                f"| {paper_col} |"
            )
    return "\n".join(lines)


def _format_search_markdown(payload: dict[str, Any]) -> str:
    results = payload.get("results") or payload.get("items") or []
    total = payload.get("total_results") or payload.get("total")
    header = f"# Search results ({len(results)}" + (f" of {total})" if total is not None else ")")
    lines = [header]
    for idx, item in enumerate(results, 1):
        if not isinstance(item, dict):
            continue
        title = item.get("title") or item.get("name") or item.get("id") or "(untitled)"
        url = item.get("url") or item.get("context_url") or ""
        bits = [
            item.get("type") or item.get("kind"),
            item.get("venue") or item.get("conference") or item.get("default_task"),
            str(item["year"]) if item.get("year") else None,
            f"{item['paper_count']} papers" if item.get("paper_count") is not None else None,
        ]
        meta = " · ".join(str(b) for b in bits if b)
        title_text = f"[{title}]({url})" if url else str(title)
        lines.append(f"{idx}. **{title_text}**" + (f" — {meta}" if meta else ""))
        if item.get("id"):
            lines.append(f"   ID: `{item['id']}`")
    if not results:
        lines.append("_No results returned._")
    return "\n".join(lines)


def _format_paper_markdown(payload: dict[str, Any]) -> str:
    title = payload.get("title") or payload.get("artifact_id") or payload.get("id") or "Paper"
    lines = [f"# {title}"]
    authors = payload.get("authors") or []
    author_names = [a.get("name") if isinstance(a, dict) else str(a) for a in authors[:8] if a]
    if author_names:
        suffix = f" (+{len(authors) - 8} more)" if len(authors) > 8 else ""
        lines.append(", ".join(a for a in author_names if a) + suffix)
    meta = [
        payload.get("conference") or payload.get("venue"),
        str(payload["year"]) if payload.get("year") else None,
        payload.get("artifact_id") or payload.get("id"),
    ]
    if any(meta):
        lines.append(" · ".join(str(m) for m in meta if m))
    if payload.get("url"):
        lines.append(f"URL: {payload['url']}")
    body = (
        payload.get("summary_markdown")
        or payload.get("text")
        or payload.get("content")
        or payload.get("abstract")
    )
    if body:
        lines.extend(["", str(body).strip()])
    elif payload.get("excerpts"):
        lines.append("")
        for excerpt in payload["excerpts"]:
            text = excerpt.get("text") if isinstance(excerpt, dict) else str(excerpt)
            if text:
                lines.append(f"> {text.strip()}")
                lines.append("")
    resources = payload.get("resources") or []
    if resources:
        lines.extend(["", "## Linked resources"])
        for res in resources[:10]:
            if not isinstance(res, dict):
                continue
            rtitle = res.get("title") or res.get("id") or "resource"
            rurl = res.get("external_url") or res.get("url") or ""
            rkind = res.get("kind") or res.get("relationship") or ""
            entry = f"[{rtitle}]({rurl})" if rurl else str(rtitle)
            lines.append(f"- {entry}" + (f" ({rkind})" if rkind else ""))
    return "\n".join(lines)


def _format_schedule_markdown(payload: dict[str, Any]) -> str:
    venue = payload.get("venue") or payload.get("venue_name") or "Conference"
    year = payload.get("year") or ""
    lines = [f"# {venue} {year} Schedule".strip()]
    events = payload.get("events") or payload.get("results") or []
    if events:
        total = payload.get("total")
        if total is not None:
            lines.append(f"Showing {len(events)} of {total} matching events")
        lines.extend(
            ["", "| Event | Type | Hub | Day / Time | URL |", "| --- | --- | --- | --- | --- |"]
        )
        for ev in events:
            if not isinstance(ev, dict):
                continue
            title = _cell(ev.get("title") or ev.get("name") or "")
            etype = _cell(ev.get("event_type") or ev.get("type") or "")
            hub = _cell(ev.get("hub") or ev.get("location") or "")
            when = _cell(
                " ".join(
                    str(p) for p in (ev.get("day"), ev.get("start_time") or ev.get("time")) if p
                )
            )
            url = ev.get("url") or ""
            lines.append(f"| {title} | {etype} | {hub} | {when} | {url} |")
        return "\n".join(lines)

    program = payload.get("program") or []
    if program:
        for hub in program:
            if not isinstance(hub, dict):
                continue
            lines.extend(["", f"## {hub.get('hub') or hub.get('name') or 'Hub'}"])
            for day in hub.get("days") or []:
                if not isinstance(day, dict):
                    continue
                lines.append(f"### {day.get('day') or day.get('date') or ''}")
                for ev in day.get("events") or []:
                    if isinstance(ev, dict):
                        lines.append(
                            f"- **{_cell(ev.get('title') or '')}** "
                            f"({_cell(ev.get('event_type') or '')})"
                        )
        return "\n".join(lines)

    lines.append("_No matching events returned._")
    return "\n".join(lines)


def _format_institution_markdown(payload: dict[str, Any]) -> str:
    name = (
        payload.get("name")
        or payload.get("title")
        or payload.get("institution_key")
        or "Institution"
    )
    lines = [f"# {name}"]
    if payload.get("url"):
        lines.append(f"URL: {payload['url']}")
    authors = payload.get("authors") or payload.get("top_authors") or []
    if authors:
        total = payload.get("authors_total") or payload.get("total")
        heading = "## Authors" + (f" ({len(authors)} of {total})" if total is not None else "")
        lines.extend(["", heading, "| Author | Papers | URL |", "| --- | ---: | --- |"])
        for aut in authors[:30]:
            if not isinstance(aut, dict):
                continue
            aname = _cell(aut.get("name") or aut.get("author_name") or aut.get("id") or "")
            papers = _cell(aut.get("n_papers") or aut.get("paper_count") or "")
            aurl = aut.get("url") or ""
            lines.append(f"| {aname} | {papers} | {aurl} |")
    directions = payload.get("top_directions") or payload.get("directions") or []
    if directions:
        lines.extend(["", "## Top directions"])
        for d in directions[:15]:
            if isinstance(d, dict):
                dtitle = _cell(d.get("title") or d.get("name") or "")
                durl = d.get("url") or ""
                lines.append(f"- [{dtitle}]({durl})" if durl else f"- {dtitle}")
    return "\n".join(lines)


def format_markdown(command: str, payload: dict[str, Any]) -> str:
    """Render a Lacuna tool payload as concise terminal-friendly Markdown."""
    if payload.get("found") is False:
        lines = [payload.get("message") or "Not found in Lacuna."]
        for match in payload.get("closest_matches") or []:
            if isinstance(match, dict):
                name = match.get("title") or match.get("name") or match.get("id")
                url = match.get("url") or ""
                lines.append(f"- {name}" + (f" ({url})" if url else ""))
        return "\n".join(lines)

    if command in {"search", "benchmarks"}:
        return _format_search_markdown(payload)
    if command == "leaderboard" or (command == "resource" and payload.get("kind") == "benchmark"):
        return _format_benchmark_markdown(payload)
    if command == "paper":
        return _format_paper_markdown(payload)
    if command == "schedule":
        return _format_schedule_markdown(payload)
    if command == "institution":
        return _format_institution_markdown(payload)

    title = payload.get("title") or payload.get("name") or payload.get("id") or command
    lines = [f"# {title}"]
    if payload.get("url"):
        lines.append(f"URL: {payload['url']}")
    for field in ("summary_markdown", "article_markdown", "markdown", "readme", "description"):
        if payload.get(field):
            lines.extend(["", str(payload[field]).strip()])
            return "\n".join(lines)
    lines.extend(["", "```json", json.dumps(payload, indent=2, ensure_ascii=False), "```"])
    return "\n".join(lines)


def _format_output(command: str, payload: dict[str, Any], *, fmt: str, compact: bool) -> str:
    resolved = ("markdown" if sys.stdout.isatty() else "json") if fmt == "auto" else fmt
    if resolved == "markdown":
        return format_markdown(command, payload)
    if compact:
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return json.dumps(payload, indent=2, ensure_ascii=False)


async def _run_with_cleanup(
    coro_factory: Callable[[], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    try:
        return await coro_factory()
    finally:
        await close_http_client()


def run_cli(argv: Sequence[str]) -> None:
    """Parse and execute a direct CLI subcommand."""
    parser = build_cli_parser()
    args = parser.parse_args(list(argv))
    if not args.command or args.command == "serve":
        raise ValueError("run_cli expects a data subcommand")
    if not os.environ.get("LACUNA_MCP_LOG_LEVEL"):
        # Avoid printing client.py error logs on top of SystemExit(str(exc)).
        logging.getLogger("lacuna_research_mcp.client").setLevel(logging.CRITICAL)
    try:
        configure_runtime_from_env()
        payload = asyncio.run(_run_with_cleanup(lambda: _dispatch_async(args)))
    except (LacunaMCPError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(_format_output(args.command, payload, fmt=args.format, compact=args.compact))
