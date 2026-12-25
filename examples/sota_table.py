# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp==2.3.0"]
# ///
"""Build an audited ML benchmark comparison table with verbatim quotes and code links.

Run: uv run examples/sota_table.py
No model API key is needed. This is a bounded retrieval workflow, not an LLM.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from mcp import Client

MCP_URL = "https://lacuna.tiptreesystems.com/api/mcp"


async def call_json(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Read structured MCP data or its JSON text fallback, surfacing tool errors."""
    result = await client.call_tool(name, arguments)
    if result.is_error:
        message = "\n".join(block.text for block in result.content if block.type == "text")
        raise RuntimeError(f"{name}: {message}")
    data = result.structured_content
    if data is None:
        text = "\n".join(block.text for block in result.content if block.type == "text")
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{name} returned a non-object payload")
    return data


def select_leaderboard(resource: dict[str, Any]) -> dict[str, Any]:
    """Pick the primary non-empty leaderboard cohort from a benchmark resource."""
    boards = [b for b in resource.get("leaderboards") or [] if isinstance(b, dict)]
    for board in boards:
        if board.get("scores"):
            return board
    if boards:
        return boards[0]
    raise ValueError(f"No leaderboard cohorts returned for benchmark {resource.get('title')!r}.")


def _match_quote(
    paper_benchmarks: dict[str, Any], benchmark_name: str, method: str, value: Any
) -> str | None:
    """Find the verbatim source quote matching this benchmark row when available."""
    wanted_bmk = benchmark_name.lower()
    wanted_method = method.lower()
    wanted_val = str(value)
    candidates = [
        item
        for group in ("proposed", "comparators", "items")
        for item in (paper_benchmarks.get(group) or [])
        if isinstance(item, dict)
    ]
    for item in candidates:
        raw_bmk = str(item.get("raw_benchmark") or "").lower()
        if wanted_bmk not in raw_bmk and raw_bmk not in wanted_bmk:
            continue
        evidence = item.get("evidence")
        quote = evidence.get("source_quote") if isinstance(evidence, dict) else None
        if not quote:
            continue
        item_method = str(item.get("method") or "").lower()
        if (
            wanted_method in item_method
            or item_method in wanted_method
            or str(item.get("value") or "") == wanted_val
        ):
            return str(quote).strip()
    return None


def _extract_resource_links(
    score_row: dict[str, Any], paper_context: dict[str, Any]
) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(title: Any, url: Any, kind: Any) -> None:
        url_str = str(url or "").strip()
        if not url_str or url_str in seen:
            return
        seen.add(url_str)
        links.append(
            {
                "title": str(title or url_str),
                "url": url_str,
                "kind": str(kind or "resource"),
            }
        )

    score_resources = score_row.get("resources")
    if isinstance(score_resources, dict):
        for kind, entries in score_resources.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict):
                    add(entry.get("title") or entry.get("slug"), entry.get("url"), kind)

    for res in paper_context.get("resources") or []:
        if not isinstance(res, dict):
            continue
        add(
            res.get("title") or res.get("id"),
            res.get("external_url") or res.get("url"),
            res.get("kind") or res.get("relationship"),
        )
    return links


async def build_sota_table(
    benchmark: str = "gsm8k",
    *,
    task: str = "",
    metric: str = "",
    split: str = "",
    regime: str = "",
    max_params_b: float | None = 8.0,
    exclude_tool_assisted: bool = True,
    limit: int = 10,
    max_papers: int = 3,
    server: Any = MCP_URL,
) -> dict[str, Any]:
    """Fetch a filtered benchmark leaderboard and attach verbatim quotes and code links."""
    if not 1 <= max_papers <= 10:
        raise ValueError("max_papers must be between 1 and 10")
    started = perf_counter()
    calls: list[dict[str, Any]] = []

    async with Client(server, read_timeout_seconds=60) as client:

        async def read(name: str, **arguments: Any) -> dict[str, Any]:
            calls.append({"tool": name, "arguments": arguments})
            return await call_json(client, name, arguments)

        resource_args: dict[str, Any] = {
            "resource_id_or_url": benchmark,
            "limit": limit,
            "exclude_tool_assisted": exclude_tool_assisted,
        }
        if task:
            resource_args["task"] = task
        if metric:
            resource_args["metric"] = metric
        if split:
            resource_args["split"] = split
        if regime:
            resource_args["regime"] = regime
        if max_params_b is not None:
            resource_args["max_params_b"] = max_params_b

        resource = await read("get_resource", **resource_args)
        if resource.get("found") is False:
            raise ValueError(resource.get("message") or f"Benchmark {benchmark!r} was not found.")

        board = select_leaderboard(resource)
        other_cohorts = [
            " · ".join(
                str(p)
                for p in (
                    c.get("metric_label") or c.get("metric_key"),
                    c.get("split"),
                    c.get("regime"),
                )
                if p
            )
            for c in (resource.get("leaderboards") or [])[1:]
            if isinstance(c, dict)
        ]
        benchmark_name = str(resource.get("title") or benchmark)
        audited_entries: list[dict[str, Any]] = []
        seen_papers: set[str] = set()
        seen_method_scores: set[tuple[str, str]] = set()

        for row in board.get("scores") or []:
            if not isinstance(row, dict):
                continue
            paper_id = row.get("paper_id") or row.get("paper")
            method_key = (
                str(row.get("method") or row.get("model") or "").strip().lower(),
                str(row.get("value")),
            )
            if not paper_id or str(paper_id) in seen_papers or method_key in seen_method_scores:
                continue
            seen_papers.add(str(paper_id))
            seen_method_scores.add(method_key)

            paper_bmks = await read(
                "get_paper", artifact_id_or_url=str(paper_id), view="benchmarks"
            )
            paper_ctx = await read(
                "get_paper",
                artifact_id_or_url=str(paper_id),
                view="context",
                figure_limit=0,
            )

            method = str(row.get("method") or row.get("model") or "")
            value = row.get("value")
            quote = _match_quote(paper_bmks, benchmark_name, method, value) or (
                str(row["evidence"]).strip() if row.get("evidence") else None
            )
            audited_entries.append(
                {
                    "method": method,
                    "score": value,
                    "metric": board.get("metric_label") or board.get("metric_key"),
                    "split": board.get("split"),
                    "regime": board.get("regime"),
                    "params_b": row.get("params_b") or row.get("inferred_params_b"),
                    "paper_id": str(paper_id),
                    "paper_title": paper_ctx.get("title") or row.get("title"),
                    "year": paper_ctx.get("year") or row.get("year"),
                    "lacuna_url": paper_ctx.get("url") or row.get("source_url") or row.get("url"),
                    "protocol": row.get("protocol"),
                    "compute": row.get("compute") or paper_bmks.get("protocol_compute"),
                    "reproducibility": paper_bmks.get("reproducibility"),
                    "source_quote": quote,
                    "resources": _extract_resource_links(row, paper_ctx),
                }
            )
            if len(audited_entries) == max_papers:
                break

    return {
        "retrieved_at": datetime.now(UTC).isoformat(),
        "benchmark": {
            "id": resource.get("resource_id"),
            "name": benchmark_name,
            "url": resource.get("url"),
            "papers_indexed": (resource.get("metrics") or {}).get("papers"),
            "scores_indexed": (resource.get("metrics") or {}).get("scores"),
        },
        "leaderboard": {
            "task": board.get("task"),
            "metric": board.get("metric_label") or board.get("metric_key"),
            "split": board.get("split"),
            "regime": board.get("regime"),
            "filters": {
                "max_params_b": max_params_b,
                "exclude_tool_assisted": exclude_tool_assisted,
            },
            "other_cohorts": [c for c in other_cohorts if c],
        },
        "audited_entries": audited_entries,
        "tool_calls": calls,
        "elapsed_seconds": round(perf_counter() - started, 3),
        "note": (
            "Scores and quotes are extracted from papers indexed in Lacuna. "
            "Verify evaluation protocols and splits in the linked sources before comparing methods."
        ),
    }


def _cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_table(report: dict[str, Any]) -> str:
    """Format an audited benchmark report as a Markdown comparison table."""
    bmk = report["benchmark"]
    lb = report["leaderboard"]
    heading = " · ".join(
        str(part)
        for part in (bmk.get("name"), lb.get("metric"), lb.get("split"), lb.get("regime"))
        if part
    )
    lines = [f"# {heading}"]
    if bmk.get("url"):
        lines.append(f"Source: {bmk['url']}")
    lines.extend(
        [
            "",
            "| Method | Score | Params | Protocol | Paper | Code / Models | Verbatim Quote |",
            "| --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for entry in report.get("audited_entries") or []:
        params = f"{entry['params_b']}B" if entry.get("params_b") is not None else ""
        protocol = _cell(entry.get("protocol") or "")
        if len(protocol) > 80:
            protocol = protocol[:77] + "..."
        title = _cell(entry.get("paper_title"))
        year = f" ({entry['year']})" if entry.get("year") else ""
        url = entry.get("lacuna_url") or ""
        paper_col = f"[{title}{year}]({url})" if title and url else f"{title}{year}"
        res_links = ", ".join(
            f"[{_cell(r['title'])}]({r['url']})" for r in (entry.get("resources") or [])[:3]
        )
        quote = _cell(entry.get("source_quote") or "")
        if len(quote) > 140:
            quote = quote[:137] + "..."
        lines.append(
            f"| {_cell(entry.get('method'))} | {_cell(entry.get('score'))} | {params} "
            f"| {protocol} | {paper_col} | {res_links or 'none linked'} | {quote} |"
        )
    other_cohorts = lb.get("other_cohorts") or []
    if other_cohorts:
        lines.extend(["", f"Other cohorts available: {', '.join(other_cohorts)}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--benchmark", default="gsm8k")
    parser.add_argument("--task", default="")
    parser.add_argument("--metric", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--regime", default="")
    parser.add_argument("--max-params-b", type=float, default=8.0)
    parser.add_argument("--no-max-params", action="store_true", help="Disable parameter cap")
    parser.add_argument(
        "--include-tool-assisted",
        action="store_true",
        help="Include tool-assisted or multi-sample search runs",
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-papers", type=int, default=3)
    parser.add_argument("--format", choices=("auto", "json", "markdown"), default="auto")
    parser.add_argument("--json", dest="format", action="store_const", const="json")
    parser.add_argument("-m", "--markdown", dest="format", action="store_const", const="markdown")
    args = parser.parse_args()

    max_params = None if args.no_max_params else args.max_params_b
    report = asyncio.run(
        build_sota_table(
            benchmark=args.benchmark,
            task=args.task,
            metric=args.metric,
            split=args.split,
            regime=args.regime,
            max_params_b=max_params,
            exclude_tool_assisted=not args.include_tool_assisted,
            limit=args.limit,
            max_papers=args.max_papers,
        )
    )
    resolved = (
        ("markdown" if sys.stdout.isatty() else "json") if args.format == "auto" else args.format
    )
    if resolved == "markdown":
        print(render_markdown_table(report))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
