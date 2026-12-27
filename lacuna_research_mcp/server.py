from __future__ import annotations

import argparse
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from functools import wraps
from typing import Any

from lacuna_research_mcp.cli import CLI_SUBCOMMANDS, build_cli_parser, run_cli
from lacuna_research_mcp.client import close_http_client, configure_runtime_from_env
from lacuna_research_mcp.config import PACKAGE_NAME, PACKAGE_VERSION, log_level_from_env
from lacuna_research_mcp.errors import LacunaMCPError
from lacuna_research_mcp.prompts import PROMPT_FUNCTIONS, PROMPT_TITLES
from lacuna_research_mcp.tools import RETIRED_TOOL_FUNCTIONS, TOOL_FUNCTIONS, TOOL_TITLES
from lacuna_research_mcp.views import (
    CARD_TOOLS,
    CARD_URI,
    VIEW_MIME_TYPE,
    card_html,
    view_resource_meta,
    view_tool_meta,
)

# The first paragraph is a self-contained summary that fits in the first 512
# characters, which is all some MCP clients (e.g. Codex) surface. Scope and the
# per-question routes follow after that boundary.
SERVER_INSTRUCTIONS = (
    "Lacuna is Tiptree Systems' read-only graph of ML/AI research and "
    "implementations: 2.3M papers (arXiv, OpenReview, NeurIPS, ICML, ICLR, CVPR, "
    "ACL), benchmark leaderboards, indexed GitHub codebases, Hugging Face datasets "
    "and models (configs and lineage), directions, authors, labs, conference "
    "schedules, and hypotheses. Full text is served for verified CC BY/BY-SA/CC0 "
    "works; others return query excerpts and links. Call show_lacuna_card once "
    "before answering and cite its canonical Lacuna URL."
    "\n\nScope and boundaries: ML/AI research, GPU/accelerator hardware "
    "architecture and systems performance (arXiv cs.AR, cs.PF: GPU "
    "microbenchmarking, Blackwell/Hopper Tensor Cores, TMEM, memory "
    "hierarchy, compilers), models, datasets, benchmarks, and ML engineering "
    "implementations. Call Lacuna when implementing, reproducing, or "
    "configuring ML methods, post-training pipelines (SFT, DPO, GRPO, RLVR "
    "in trl, verl, open-instruct), GPU kernels (cutlass, flash-attention, "
    "DeepGEMM, flashinfer, triton), inference engines (vllm, sglang), "
    "Hugging Face checkpoints (stop tokens, chat templates, parameter scale, "
    "base-model lineage), or dataset splits/schemas. Lacuna has no reference "
    "lists or citation graph, and does not cover non-ML web/SQL/UI syntax "
    "errors, clinical trials, wet-lab biology, econometrics, biographies, or "
    "news. For conferences commonly known by an acronym, search using the "
    "standard acronym (for example, NeurIPS, ICML, ICLR, CVPR, or ACL); "
    "expanded conference names may not be indexed."
    "\n\nChoose the route by the question. When the question is about people or "
    "a field, do not stop at a list of papers:"
    "\n- One known paper (arXiv ID, DOI, or an arXiv, DOI or OpenReview URL): "
    "get_paper accepts these directly. Its default context view puts 3-tier "
    "implementations (official_code, library_implementations with path/symbol/"
    "start_line in repos like huggingface/trl or vllm-project/vllm, and "
    "community_implementations) and linked resources near the top; "
    'view="fulltext" returns licensed full text (CC BY, CC BY-SA, or CC0 with '
    "license_url) or BM25-ranked relevant query excerpts (up to 8,000 chars, "
    'capped at 25% of the paper) plus canonical source links. Pass query="..." '
    "to target specific equations, methods, or tables."
    '\n- Literature on a topic: search_lacuna(search_type="paper"), then '
    "get_paper on the few results that matter."
    "\n- Benchmarks, leaderboards or SOTA numbers: get_resource with the "
    'benchmark\'s name (for example "gsm8k", "IN-1K", "MS-COCO", "gpqa-diamond"), '
    "optionally filtering with max_params_b, has_code=True, has_weights=True, or "
    "exclude_tool_assisted=True (results also list sibling variants), or call "
    "search_benchmarks to find a benchmark by topic or modality. For every score "
    "one paper reports, with verbatim source quotes and compute details, use "
    'get_paper(view="benchmarks").'
    "\n- Conference schedules & programs (e.g. NeurIPS 2026 across Sydney, "
    "Atlanta, and Paris): search_conference_schedule for talks, tutorials, "
    'workshops, rooms, local times, and paper poster/oral slots; its "program" '
    "view gives the chronological schedule by hub and day."
    '\n- Who works on a topic: search_lacuna(search_type="cluster") to find the '
    "research direction, then get_direction for its leading authors. Use "
    "get_author_context for one person and get_author_neighbors for similar "
    "researchers."
    "\n- What a university, lab or company publishes: "
    'search_lacuna(search_type="institution"), then get_institution_context.'
    '\n- What a venue published: search_lacuna(search_type="venue"), then '
    "get_venue_context, optionally for one year."
    "\n- Where a field is heading: get_direction for the map of a direction and "
    'its neighbors; search_lacuna(search_type="hypothesis") and get_hypothesis '
    "for open research ideas."
    "\n- Code, datasets or models: pass a GitHub/HF owner/repo slug directly to "
    'get_resource, or call search_lacuna(search_type="resource", '
    'resource_kind="codebase"|"dataset"|"model", sort="popular"|"linked"|"relevance"). '
    'For indexed codebases (check available_views), use view="tree", '
    'view="search" (with query=...), and view="file" (with path=...) to read '
    "implementations directly. Models return model_config and model_lineage "
    "(ancestor_chain, derived_models); datasets return dataset_profile and "
    "dataset_playbook. Full README and file text are served only for resources "
    "with a verified open-source or Creative Commons license; other resources "
    'return bounded previews or view="search" snippets and canonical links.'
    "\n- Missing context, caveats, duplicates, or tool suggestions: before "
    "finishing, call submit_lacuna_note(subject, content, task_context) "
    "whenever you verify an unlinked repo/model/paper, a benchmark protocol "
    "caveat, duplicate records, or hit a missing filter or field in Lacuna's "
    "tools that forced extra workarounds."
    "\n\nKeep calls small. Default views are compact; request a full view only "
    "when a field you need is missing. One well-phrased search is better than "
    "several paraphrases of it. Lookup tools (`search_lacuna`, `get_paper`, "
    "`get_resource`, `get_direction`, `get_author_context`, etc.) do not show "
    "a visual card to the reader: once your lookups are done and right before "
    "writing your final answer, call `show_lacuna_card(items=[...])` once with "
    "the 1–4 primary Lacuna papers, benchmarks, codebases/datasets/models, "
    "authors, or directions your answer cites so the user sees one curated "
    "interactive card (figures, leaderboards, linked code, and follow-up Q&A) "
    "and you get their canonical Markdown links. Skip `show_lacuna_card` only "
    "when no relevant Lacuna items were found. Link every cited entity with its "
    "Lacuna `url` (`paper.url` in fulltext view)."
)


def _load_mcp_server() -> Any:
    # Deferred so main() can turn a missing optional MCP dependency into a clear CLI error.
    from mcp.server.mcpserver import MCPServer

    return MCPServer


_NOTE_TOOLS = frozenset({"submit_lacuna_note"})


def _tool_annotations(tool_name: str, title: str) -> Any:
    # Deferred import mirrors _load_mcp_server so a missing mcp dependency still
    # surfaces as a clear CLI error rather than an import failure at module load.
    from mcp.types import ToolAnnotations

    # Read tools issue GET requests against the Lacuna API; note tools submit
    # non-destructive notes to /api/v1/notes.
    # These are advisory hints for MCP clients, not security enforcement. The
    # Claude directory reads the display name from annotations.title.
    is_read_only = tool_name not in _NOTE_TOOLS
    return ToolAnnotations(
        title=title,
        readOnlyHint=is_read_only,
        destructiveHint=False,
        idempotentHint=is_read_only,
        openWorldHint=True,
    )


@asynccontextmanager
async def _lifespan(_server: Any) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await close_http_client()


def _unsupported_python_message(
    version_info: tuple[int, int, int, str, int] | None = None,
) -> str | None:
    """Return an actionable error for interpreters known to break the MCP SDK.

    Python 3.14 prereleases before 3.14.0rc3 lack the ``prefer_fwd_module``
    argument of ``typing._eval_type``. Pydantic (used by the MCP SDK) passes it on
    every 3.14 interpreter, so importing ``mcp`` crashes with an opaque
    ``TypeError`` raised while building ``mcp_types`` models. Older uv releases
    installed 3.14.0rc2 as their managed "3.14", which ``uvx`` then selects.
    """
    major, minor, micro, releaselevel, serial = version_info or sys.version_info
    if (major, minor, micro) != (3, 14, 0) or releaselevel == "final":
        return None
    if releaselevel == "candidate" and serial >= 3:
        return None
    suffix = {"alpha": "a", "beta": "b", "candidate": "rc"}.get(releaselevel, releaselevel)
    return (
        f"Python 3.14.0{suffix}{serial} is a prerelease that the MCP SDK cannot run on. "
        "Install a released Python 3.14 (update uv with `uv self update`, then run "
        "`uv python install 3.14`), or pick another version: "
        "`uvx --python 3.13 lacuna-research-mcp`."
    )


def _with_tool_errors(tool_func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    # Keep MCP imports deferred until server creation, after the interpreter check.
    from mcp.server.mcpserver.exceptions import ToolError

    @wraps(tool_func)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return await tool_func(*args, **kwargs)
        except (LacunaMCPError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    return wrapped


def _hide_retired_tools(app: Any) -> None:
    """Leave retired tools out of the tool list; calling them still works."""
    retired = {tool_func.__name__ for tool_func in RETIRED_TOOL_FUNCTIONS}
    list_all_tools = app.list_tools

    async def list_tools() -> list[Any]:
        return [tool for tool in await list_all_tools() if tool.name not in retired]

    app.list_tools = list_tools


def create_mcp() -> Any:
    configure_runtime_from_env()
    log_level = log_level_from_env()
    mcp_server = _load_mcp_server()
    app = mcp_server(
        "lacuna-research-search",
        instructions=SERVER_INSTRUCTIONS,
        version=PACKAGE_VERSION,
        lifespan=_lifespan,
        log_level=log_level,
        # Nothing here ever changes at runtime, so listeners would wait forever.
        # Over HTTP each listener holds a request open for its whole session.
        subscriptions=False,
    )
    for tool_func in TOOL_FUNCTIONS:
        title = TOOL_TITLES[tool_func.__name__]
        app.tool(
            title=title,
            annotations=_tool_annotations(tool_func.__name__, title),
            meta=view_tool_meta(CARD_URI) if tool_func.__name__ in CARD_TOOLS else None,
        )(_with_tool_errors(tool_func))
    for tool_func in RETIRED_TOOL_FUNCTIONS:
        app.tool()(_with_tool_errors(tool_func))
    _hide_retired_tools(app)
    app.resource(
        CARD_URI,
        name="card",
        title="Lacuna card",
        description="Card view of a tool result for hosts that render MCP Apps.",
        mime_type=VIEW_MIME_TYPE,
        meta=view_resource_meta(),
    )(card_html)
    for prompt_func in PROMPT_FUNCTIONS:
        app.prompt(title=PROMPT_TITLES[prompt_func.__name__])(prompt_func)
    return app


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lacuna-research-mcp", description="Run the Lacuna Research MCP server."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="stdio for local MCP clients (default); streamable-http to serve over HTTP",
    )
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http bind address")
    parser.add_argument("--port", type=int, default=8000, help="streamable-http bind port")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv:
        first = effective_argv[0]
        if first in {"-V", "--version"}:
            print(f"{PACKAGE_NAME} {PACKAGE_VERSION}")
            return
        if first in {"-h", "--help"}:
            build_cli_parser().print_help()
            return
        if first == "serve":
            effective_argv = effective_argv[1:]
        elif first in CLI_SUBCOMMANDS:
            unsupported = _unsupported_python_message()
            if unsupported is not None:
                raise SystemExit(unsupported)
            run_cli(effective_argv)
            return

    args = _parse_args(effective_argv)
    unsupported = _unsupported_python_message()
    if unsupported is not None:
        raise SystemExit(unsupported)
    try:
        app = create_mcp()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    except ModuleNotFoundError as exc:
        if exc.name == "mcp" or (exc.name is not None and exc.name.startswith("mcp.")):
            raise SystemExit(
                "Missing dependency: install this project first, e.g. "
                "`python -m pip install -e .` from the repository root"
            ) from exc
        raise
    if args.transport == "stdio":
        app.run()
        return
    # Every tool is a single request/response call, so the HTTP server keeps no
    # per-client session state and answers with plain JSON instead of a stream.
    app.run(
        "streamable-http",
        host=args.host,
        port=args.port,
        stateless_http=True,
        json_response=True,
    )


if __name__ == "__main__":
    main()
