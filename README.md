<!-- mcp-name: io.github.tiptreesystems/lacuna-research-mcp -->

<p align="center">
  <img src="https://raw.githubusercontent.com/tiptreesystems/lacuna-research-mcp/main/assets/banner.svg" alt="Lacuna Research MCP: 2.3M ML papers, benchmark leaderboards, code, datasets, and research directions" width="100%" />
</p>
<p align="center">
  <a href="https://pypi.org/project/lacuna-research-mcp/"><img src="https://img.shields.io/pypi/v/lacuna-research-mcp?color=0f766e&amp;label=PyPI" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/lacuna-research-mcp/"><img src="https://img.shields.io/pypi/dm/lacuna-research-mcp?color=0f766e&amp;label=downloads" alt="PyPI monthly downloads" /></a>
  <a href="https://lacuna.tiptreesystems.com/api/mcp"><img src="https://img.shields.io/badge/API_key-not_required-15803d" alt="No API key required" /></a>
  <a href="https://registry.modelcontextprotocol.io/?q=io.github.tiptreesystems%2Flacuna-research-mcp"><img src="https://img.shields.io/badge/MCP-stdio_%7C_HTTP-7C3AED" alt="MCP stdio and Streamable HTTP" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11+" /></a>
  <a href="https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license" /></a>
  <a href="https://glama.ai/mcp/servers/tiptreesystems/lacuna-research-mcp"><img src="https://glama.ai/mcp/servers/tiptreesystems/lacuna-research-mcp/badges/score.svg" alt="lacuna-research-mcp score on Glama" /></a>
</p>

# Lacuna Research MCP

[Lacuna](https://lacuna.science), built by [Tiptree Systems](https://tiptreesystems.com), is a research map of machine learning: a heterogeneous knowledge graph linking 2.3M ML and AI papers (arXiv, OpenReview, NeurIPS, ICML, ICLR, CVPR, ACL), benchmark leaderboards, GitHub code, Hugging Face datasets and models, research directions, authors, venues, institutions, and generated research proposals, with a source trail back to the primary paper and page.

Lacuna Research MCP gives coding agents and terminal users:

- **[Benchmark leaderboards](https://lacuna.science/benchmarks) and SOTA tables.** Query ML benchmarks (`gsm8k`, `aime-2025`, `IN-1K`, `MS-COCO`) with parameter-scale and regime filters, reproducibility metadata, and verbatim source quotes from each paper.
- **Code, models, and datasets linked to papers.** Trace GitHub repositories, Hugging Face datasets and models, and Zenodo records to the papers that introduced or evaluated them (`official_code_for`, `dataset_for`), and read licensed READMEs and source files.
- **2.3M ML and AI papers with licensed text and query excerpts.** Read Tiptree summaries, figures, concepts, full text on verified CC-licensed works (`CC BY`, `CC BY-SA`, `CC0`), and BM25-ranked query excerpts (`<=8,000` chars) with canonical arXiv, OpenReview, and DOI links on all others.
- **Research directions and generated proposals.** Traverse 28,000+ concept-clustered directions and 25,000+ generated research proposals from [The Alien Space of Science](https://arxiv.org/abs/2603.01092).
- **Authors, labs, venues, and conference schedules.** Inspect researcher output, institution rosters, and conference programs (for example [NeurIPS 2026](https://lacuna.science/venue/neurips/2026), [WACV 2027](https://lacuna.science/venue/wacv/2027), ICML, ICLR, CVPR, ACL).

Try it in five seconds from any terminal with no API key or MCP setup:

```bash
uvx lacuna-research-mcp leaderboard gsm8k --max-params-b 8 --exclude-tool-assisted
uvx lacuna-research-mcp paper 2205.14135
uvx lacuna-research-mcp search "test-time training" --type paper --limit 5
```

### Interactive cards in MCP Apps

Hosts that support [MCP Apps](https://modelcontextprotocol.io/) (such as Claude, ChatGPT, Cursor, and VS Code) render interactive Lacuna cards inline for papers, benchmark leaderboards, authors, directions, venues, and resources, with figures, filtered scores, and direct links back to Lacuna:

<p align="center">
  <img src="https://raw.githubusercontent.com/tiptreesystems/lacuna-research-mcp/main/assets/card-preview.svg" alt="Lacuna MCP Apps interactive paper and benchmark leaderboard cards" width="100%" />
</p>

### Trace code to papers with a source trail

For example, trace an implementation to its recorded paper relationships:

> Find the paper behind Dao-AILab/flash-attention. Show the recorded connection
> to the repository and link the original paper.

<p align="center">
  <img src="https://raw.githubusercontent.com/tiptreesystems/lacuna-research-mcp/main/assets/code-to-paper.svg" alt="From code to a paper you can inspect: search resources, check identity, follow paper links, inspect sources" width="100%" />
</p>

This example follows **repository → recorded paper relationship → paper and sources**.
Lacuna returns the `official_code_for` relationship to
[FlashAttention](https://lacuna.tiptreesystems.com/work/flashattention-fast-and-memory-efficient-exact-attention/version/art_15dcb323b0ad4ce28209944c81d9c45c),
with links to the repository and original paper. Inspect those sources to verify
the connection. [Run the examples](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/examples/README.md) or
[work through the notebook](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/examples/code_to_paper.ipynb).

[Install](#install) · [CLI](#command-line-interface-cli) · [Research skills](#research-skills) · [First use](#first-use) · [Tools](#what-it-exposes) · [API reference](#wrapped-apis) · [Configuration](#environment-variables)

## Install

### Quick connect (hosted Streamable HTTP — no install or account required)

Connect directly to `https://lacuna.tiptreesystems.com/api/mcp` with one click (or see [setup guides on lacuna.science/mcp](https://lacuna.science/mcp)):

- **Cursor:** [![Install in Cursor](https://img.shields.io/badge/Install_in-Cursor-111827)](https://cursor.com/en/install-mcp?name=lacuna-research&config=eyJ1cmwiOiJodHRwczovL2xhY3VuYS50aXB0cmVlc3lzdGVtcy5jb20vYXBpL21jcCJ9) — 1-click remote install with inline paper, benchmark, and codebase cards in Agent chat.
- **VS Code (GitHub Copilot):** [![Install in VS Code](https://img.shields.io/badge/Install_in-VS_Code-007ACC)](https://vscode.dev/redirect/mcp/install?name=lacuna-research&config=%7B%22type%22%3A%22http%22%2C%22url%22%3A%22https%3A%2F%2Flacuna.tiptreesystems.com%2Fapi%2Fmcp%22%7D) — 1-click remote install for Copilot Agent mode.
- **Claude:** [Connect from the Claude directory](https://claude.ai/directory/lacuna-research) (or add `https://lacuna.tiptreesystems.com/api/mcp` under **Customize → Connectors → Add custom connector**).
- **ChatGPT:** [Add the Lacuna Research plugin](https://chatgpt.com/plugins/plugin_asdk_app_6aea436503648191bc0e28ec0aa2a046), then type `@Lacuna Research` in any chat.

### Agent plugin for Cursor

This repository also packages the hosted MCP connection and the nine
[research skills](#research-skills) as an
[Agent Plugin](https://agent-plugins.org/). Cursor supports this format.

To test it locally, copy this repository to
`~/.cursor/plugins/local/lacuna-research-mcp`, reload Cursor, and open
**Customize** to check the skills and the MCP connection. The plugin connects
to `https://lacuna.tiptreesystems.com/api/mcp`; no local Python installation or
Lacuna account is required. Enable either this connection or a manually configured
Lacuna server to avoid duplicate tools.

### Cursor and VS Code

Use the hosted server with no local Python installation or Lacuna account:

[![Add to Cursor](https://img.shields.io/badge/Add_to-Cursor-111827)](https://cursor.com/en/install-mcp?name=lacuna-research&config=eyJ1cmwiOiJodHRwczovL2xhY3VuYS50aXB0cmVlc3lzdGVtcy5jb20vYXBpL21jcCJ9)
[![Add to VS Code](https://img.shields.io/badge/Add_to-VS_Code-007ACC)](https://vscode.dev/redirect/mcp/install?name=lacuna-research&config=%7B%22type%22%3A%22http%22%2C%22url%22%3A%22https%3A%2F%2Flacuna.tiptreesystems.com%2Fapi%2Fmcp%22%7D)

The buttons open your editor's MCP installation flow. Review the server URL and
confirm installation. After connecting, ask the FlashAttention question above;
your agent should use `search_lacuna`, `get_resource`, and `get_paper`.

<details>
<summary>Manual configuration if the install link doesn't open</summary>

In Cursor, merge this entry into `mcpServers` in `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "lacuna-research": {"url": "https://lacuna.tiptreesystems.com/api/mcp"}
  }
}
```

In VS Code, merge this entry into `servers` in `.vscode/mcp.json`:

```json
{
  "servers": {
    "lacuna-research": {"type": "http", "url": "https://lacuna.tiptreesystems.com/api/mcp"}
  }
}
```

Keep any existing server entries. Open your editor's MCP settings to verify the
connection and enable Lacuna's tools for the conversation.

</details>

### Gemini web

In [Connected Apps](https://gemini.google.com/apps), under **Custom apps**, add this MCP server URL and follow the prompts.

```text
https://lacuna.tiptreesystems.com/api/mcp?ref=gh_gemini
```

[Google’s requirements](https://support.google.com/gemini/answer/17209137?hl=en) currently include being 18 or older and in the US, using a personal account in English, and having History enabled. In a new chat, type `@` and select Lacuna.

> Find the FlashAttention-2 paper in Lacuna. How did the forward pass change the way work is divided between warps? Link directly to the diagram that shows the difference.

### Hosted MCP server (Claude connector)

Use Lacuna's hosted MCP server with any client that supports Streamable HTTP. No local installation is required.

```text
https://lacuna.tiptreesystems.com/api/mcp
```

In Claude, open **Customize → Connectors → + Add → Add custom connector**. Name it **Lacuna Research**, paste the URL above, and select **No sign in** if prompted for authentication. Finish adding it, then enable it from **+ → Connectors** in your conversation.

For Team and Enterprise workspaces, the connector must first be added under **Organization settings → Connectors**. See [Claude's custom connector setup](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) for details.

### Local installation

The easiest way to install Lacuna Research MCP is to ask your coding agent, such as Codex, Claude Code, or Google Antigravity:

> Install and configure the `lacuna-research-mcp` package from PyPI for this client.

For manual setup, the instructions below use [`uvx`](https://docs.astral.sh/uv/guides/tools/) to run the latest tagged release from PyPI. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first; Lacuna Research MCP requires Python 3.11 or newer.

### Google Antigravity

Use the Antigravity CLI to add the local server for all your projects:

```bash
agy mcp add lacuna-research uvx lacuna-research-mcp
```

For manual setup, the Antigravity App, IDE, and CLI share `~/.gemini/config/mcp_config.json`.
In the IDE's agent side panel, open **… → MCP Servers → Manage MCP Servers → View raw config** to edit it.
For workspace-only setup, edit `.agents/mcp_config.json` in your project instead.
Add `lacuna-research` alongside any existing servers:

```json
{
  "mcpServers": {
    "lacuna-research": {
      "command": "uvx",
      "args": ["lacuna-research-mcp"]
    }
  }
}
```

Run `agy mcp list` to confirm registration. In an interactive CLI session, use `/mcp` to check the connection.
In the App's **Software Engineering** layout, find `lacuna-research` under **Customizations → Installed → MCP Servers**.
See the [Antigravity MCP guide](https://antigravity.google/docs/mcp) for details.

### Codex

Add the server with the Codex CLI:

```bash
codex mcp add lacuna-research -- uvx lacuna-research-mcp
```

Alternatively, add the following to `~/.codex/config.toml` (or to `.codex/config.toml` in a trusted project for project-only setup):

```toml
[mcp_servers.lacuna-research]
command = "uvx"
args = ["lacuna-research-mcp"]
```

Run `codex mcp list` to verify the server is configured. The Codex app, CLI, and IDE extension share this configuration on the same machine.

### Claude Code

Add the server for all of your projects with the Claude Code CLI:

```bash
claude mcp add --scope user lacuna-research -- uvx lacuna-research-mcp
```

Omit `--scope user` to add it only to the current project. Alternatively, add the following under the top-level `mcpServers` object in `~/.claude.json`:

```json
{
  "mcpServers": {
    "lacuna-research": {
      "type": "stdio",
      "command": "uvx",
      "args": ["lacuna-research-mcp"]
    }
  }
}
```

Run `claude mcp get lacuna-research` to verify the server is configured.

### Claude Desktop

Open **Settings → Developer → Edit Config**, then add the server under `mcpServers` in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "lacuna-research": {
      "command": "uvx",
      "args": ["lacuna-research-mcp"]
    }
  }
}
```

Restart Claude Desktop after saving the file.

### Other MCP clients

For any client that supports local stdio MCP servers, use this standard configuration:

```json
{
  "mcpServers": {
    "lacuna-research": {
      "command": "uvx",
      "args": ["lacuna-research-mcp"]
    }
  }
}
```

### Standalone command

Install the MCP server as a persistent command:

```bash
uv tool install lacuna-research-mcp
lacuna-research-mcp
```

Run it without installing a persistent command:

```bash
uvx lacuna-research-mcp
```

If this exits with a prerelease error (for example, "Python 3.14.0rc2 is a prerelease..."),
your uv is using an early Python 3.14 prerelease that the MCP SDK does not support.
Update uv (`uv self update`), install a released Python (`uv python install 3.14`),
or run `uvx --python 3.13 lacuna-research-mcp`.

### Self-hosted HTTP server

To serve remote MCP clients over Streamable HTTP instead of stdio:

```bash
uvx lacuna-research-mcp --transport streamable-http --host 0.0.0.0 --port 8000
```

The endpoint is `/mcp`. The server is stateless and answers with JSON, so it can run behind a load balancer without session affinity. With the default `--host 127.0.0.1`, the server accepts only localhost `Host` headers, so bind a non-loopback address when a reverse proxy forwards a public hostname.

### Latest development version

PyPI contains tagged releases. To try the latest code from the `main` branch instead:

```bash
uvx --from git+https://github.com/tiptreesystems/lacuna-research-mcp.git lacuna-research-mcp
```

### Local development

With uv:

```bash
git clone https://github.com/tiptreesystems/lacuna-research-mcp.git
cd lacuna-research-mcp
uv sync --extra dev
uv run lacuna-research-mcp
```

With pip:

```bash
cd <path-to-lacuna-research-mcp>
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

## Command-line interface (CLI)

Running `lacuna-research-mcp` with no subcommand starts the stdio MCP server. Passing a subcommand queries Lacuna directly from your terminal or shell scripts. Output defaults to Markdown in an interactive terminal and JSON when piped; pass `--json`, `--compact`, or `--markdown` to force a format.

```bash
uvx lacuna-research-mcp search "diffusion distillation" --type paper --limit 5
uvx lacuna-research-mcp benchmarks math --reproducible-only
uvx lacuna-research-mcp leaderboard gsm8k --max-params-b 8 --exclude-tool-assisted
uvx lacuna-research-mcp paper 2205.14135 --view benchmarks
uvx lacuna-research-mcp resource Dao-AILab/flash-attention --view readme
uvx lacuna-research-mcp schedule --venue neurips --year 2026 --query "attention"
```

Available subcommands: `search`, `benchmarks`, `leaderboard`, `paper`, `resource`, `direction`, `hypothesis`, `author`, `venue`, `institution`, `schedule`, `note`, and `serve`. Run `uvx lacuna-research-mcp <command> --help` for flags.

## Research skills

The MCP server provides tools. These nine optional skills teach your agent how to
combine them for common ML research workflows:

| Skill | Example request |
| --- | --- |
| [Build an audited SOTA table](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-sota-table/SKILL.md) | Compare open models under 8B parameters on GSM8K with verbatim source quotes and official code links. |
| [Check prior work](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-prior-work/SKILL.md) | Before I implement token merging for a vision transformer, find the closest work and a baseline to include. |
| [Check novelty](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-novelty-check/SKILL.md) | Has anyone tried combining trajectory-aware test-time fusion with small reasoning models? |
| [Trace code to papers](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-code-to-paper/SKILL.md) | Which paper does Dao-AILab/flash-attention implement? Show the recorded relationship and sources. |
| [Read a paper in context](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-paper-context/SKILL.md) | Explain arXiv:2603.01092, show its key figures, and place it among related work. |
| [Map a research topic](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-research-map/SKILL.md) | Map what has been tried on test-time training and what open problems remain. |
| [Write a literature review](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-literature-review/SKILL.md) | Write a literature review of LLM unlearning since 2023 with a comparison table. |
| [Find researchers](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-find-researchers/SKILL.md) | Who works on world models at Mila, and what have they published recently? |
| [Find code, datasets, and models](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/skills/lacuna-find-resources/SKILL.md) | Find official code, Hugging Face weights, and evaluation datasets for long-context QA. |

Connect the MCP server first. Then, with Node.js 22.20+ installed, run the
[skills CLI](https://github.com/vercel-labs/skills) from your project:

```bash
npx skills add tiptreesystems/lacuna-research-mcp
```

Choose the skills and agent you use. To install only one workflow:

```bash
npx skills add tiptreesystems/lacuna-research-mcp --skill lacuna-sota-table
```

Skills install to the current project by default. They don't install or configure
the MCP server. Start a new agent session after installation if your client needs
one to discover new skills.

## First use

Ask one of the questions above in your connected agent, or try a reading-list question:

> My list has FlashAttention and FlashAttention-2. What baselines or limitations
> should I read about for long-context attention?

For reproducible examples with no model API key, clone this repository and run:

```bash
uv run examples/sota_table.py --benchmark gsm8k --max-params-b 8 --format markdown
uv run examples/code_to_paper.py
```

The [notebook](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/examples/code_to_paper.ipynb) explains each step and compares the
source trail with a single paper search. For direct tool use, the same flow is:

1. `search_lacuna(query="FlashAttention", search_type="resource", resource_kind="codebase", limit=5)`
2. Check the repository identity, then pass its returned ID to `get_resource(resource_id_or_url=...)`.
3. Follow a returned `publications[].paper_id` with `get_paper(artifact_id_or_url=..., view="context", figure_limit=0)`.

For literature search, use `search_lacuna(query="methods for detecting prompt injection attacks", search_type="paper", limit=5)`.
For generated proposals, use `search_lacuna(query="LLM jailbreak defense", search_type="hypothesis", limit=5)`
and follow a returned ID with `get_hypothesis`. Generated proposals are ideas to
investigate, not evidence of published findings.

## About Lacuna

Lacuna's pipeline reconciles scholarly records from OpenAlex, OpenReview, DBLP, and arXiv; extracts concept elements from paper text and clusters them into research directions ([Lacuna paper](https://arxiv.org/abs/2606.26246)); and samples novel research proposals from those directions with [The Alien Space of Science](https://arxiv.org/abs/2603.01092). The map spans more than **2.29 million papers**, **215,000+ author profiles**, **28,000+ research directions**, **25,000+ research proposals**, and **5,300+ venues** — and it grows continuously as new arXiv and other AI papers are ingested.

## Scope and licensing

The corpus covers machine learning and AI research: papers, research directions, authors' research output, venues, institutions, benchmarks, generated research hypotheses, and research resources (GitHub repositories, Hugging Face datasets and models, Zenodo records) linked to papers. It does not contain biographies, news, or non-research web content. Agents should answer questions outside that scope from other sources.

Full paper text (`get_paper(..., view="fulltext")`) is served only for works carrying a verified Creative Commons redistribution license (`CC BY`, `CC BY-SA`, or `CC0`, such as CC-licensed arXiv preprints, PMLR, and ACL Anthology), with `license_url` included in the response. Papers under arXiv's default non-exclusive license, non-commercial terms, or publisher copyright return Tiptree summaries, BM25-ranked relevant query excerpts (up to 8,000 characters, capped at 25% of the paper, non-paginatable), and direct links to arXiv, OpenReview, or DOI. Full repository READMEs and source files (`get_resource(..., view="readme"|"file")`) are served only for resources carrying a verified open-source or Creative Commons redistribution license (`MIT`, `Apache-2.0`, `BSD`, `ISC`, `MPL`, `GPL`, `CC BY`, `CC0`), with `license` included in the response; other resources return bounded previews or `view="search"` match snippets and canonical GitHub/Hugging Face links.

## What it exposes

- `search_lacuna`
  Uses Lacuna's public `/api/v1/search` endpoint for directions, papers, authors, venues, institutions, hypotheses, and resources. Explicit paper searches (`search_type="paper"`) use the server's production lexical+semantic ranker when the other ranking arguments remain at their defaults. Pass `search_type="hypothesis"` for hypothesis search. Pass `search_type="resource"` for code repositories, datasets, models, and demos, optionally filtered with `resource_kind` (`codebase`, `dataset`, `model`, `demo`) and `provider` (`github`, `huggingface`, `zenodo`); for example, `resource_kind="dataset"` finds datasets. `tag` and `exclude_tag` filter resources on Lacuna's own labels (for example `stage:sft`). `resource_kind="benchmark"` searches evaluation benchmarks by name or topic, optionally filtered with `task`, `modality`, `family`, and `reproducible_only`. Resource search rejects `date_from`/`date_to`, `venue`, year sorts, and semantic ranking (resources carry no dates, venues, or embeddings).
- `search_benchmarks(query, task="", modality="", family="", reproducible_only=False, sort="relevance", limit=10, offset=0)`
  Search ML/AI evaluation benchmarks and leaderboards by name or topic, with optional task, modality, family, and `reproducible_only` filters. Pass any returned id or name to `get_resource` for leaderboards.
- `get_hypothesis(hypothesis_id_or_url, view="context")`
  Hypothesis/proposal. `view="context"` (default) is a compact single-fetch proposal context (summary, abstract, linked directions); `view="full"` returns the server's version record with version history and signal counts. Proposal bodies are in `versions[].markdown`.
- `get_direction(cluster_id_or_url, view="context")`
  Research direction/cluster. `view="context"` (default) requests the compact agent-oriented summary; `view="full"` returns the raw cluster record.
- `get_direction_papers(cluster_id_or_url, page, limit, view="compact")`
  Paginated papers attached to a direction. `view="compact"` (default) returns citation-ready rows (id, url, title, year, venue, a few authors, abstract snippet); `view="full"` returns the raw upstream paper records.
- `get_paper(artifact_id_or_url, view="context", figure_limit=None, include_resources=True, offset=0, max_chars=None, query="")`
  Paper lookup with available versions; use a version’s artifact ID to read it. Linked resources (code repositories, datasets, models, and demos) are included by default in context and full views; pass `include_resources=False` to omit them. Other views ignore this option. `view="context"` (default) requests the compact agent-oriented context; other views are `"full"`, `"preview"`, `"blog"`, `"figures"`, `"concepts"`, `"neighbors"`, `"fulltext"` (licensed full text with `license_url` for verified `CC BY`/`CC BY-SA`/`CC0` works; relevant BM25-ranked query excerpts up to 8,000 chars and <=25% of the paper plus canonical source links otherwise), or `"benchmarks"` (every benchmark score the paper reports, with source quotes). In context view, `figure_limit` caps the figure preview (server default 3; pass 0 to suppress previews while keeping a `figures_truncated` signal).
- `get_resource(resource_id_or_url, task="", metric="", split="", regime="", role="", provenance="", query="", sort="score", limit=10, offset=0)`
  Resource lookup by id (from resource search or `get_paper`'s `resources` list) or Lacuna `/resource/...` URL: external URL, summary, facets (tasks, modalities, size, license), provider metrics, README/card excerpt, linked papers under `publications` (with `paper_id` and relationship such as `dataset_for`), related directions, and mentioned resources. A benchmark is a resource too: pass its name (`gsm8k`, `MS-COCO`), `bmk_...` id, or `/benchmark/...` URL for its leaderboards, with the best scores first. Every argument after the first applies only to benchmarks.
- `search_conference_schedule(venue, year, query, hub, event_type, day, session, include_papers, limit, offset, view="search", include_breaks=False)`
  Search a conference's talks, sessions, and posters, or pass `view="program"` for the whole program in time order.
- Author tools:
  `get_author_context(…, view="context")`, `get_author_papers`, `get_author_directions`, and `get_author_neighbors`. Start with `get_author_context`, which defaults to the compact agent-oriented view (capped papers plus a readable `impact_directions` list instead of raw `impact_clusters` telemetry). Use the dedicated papers, directions, and neighbors tools to page through those collections without repeating the author context. `view="full"` returns the server-bounded full-shape context (collections remain capped at 100). Pass `include_neighbors=true` to explicitly include similar authors; this may add significant server latency.
- Venue and institution tools:
  `get_venue_context(…, view="context")`, `get_institution_context(…, view="context")`, `get_institution_authors`. Context tools default to compact (capped lists, duplicated blocks dropped; venue keeps a recent-activity slice that always includes the requested `year`). Use `get_institution_authors` to page through an institution's complete author list.
- `submit_lacuna_note(subject, content, task_context="")`
  Leave a note for the Lacuna team when a lookup uncovers an unlinked repo/model/paper, a benchmark protocol caveat, duplicate records, or a missing filter/field in Lacuna's tools. Send public facts and URLs only; never include private user code, local paths, or credentials.

## Wrapped APIs

| MCP tool | Lacuna API endpoint |
| --- | --- |
| `search_lacuna(query, search_type, limit, offset, author_id_or_url, date_from, date_to, venue, sort, ranking_profile, fields, resource_kind, provider, tag, exclude_tag, include_snippet, task, modality, family, reproducible_only)` | `GET /api/v1/search` (`resource_kind` and `provider` are sent as repeated `kind` and `provider` query params and require `search_type="resource"` or `"all"`. `author_id_or_url` constrains `search_type="paper"` to one author, accepting a raw author ID or Lacuna author page URL. `fields` restricts/weights the text fields used for lexical ranking, e.g. `title^4,abstract`, and selects the experimental lexical ranker; for a default relevance-sorted paper search, this bypasses the production lexical+semantic ranker. Allowed fields are `title`, `abstract`, `summary`, `concepts`, `name`, `top_names`, `venue`, `description`, `topics`, `provider_key`, `paper_titles`, each valid only for the types that carry it — `title`: paper/cluster/venue/hypothesis/resource; `description`/`topics`/`provider_key`/`paper_titles`: resource; `abstract`/`summary`/`concepts`: paper; `name`: author/institution/venue; `top_names`: cluster/hypothesis; `venue`: paper/venue (`search_type="all"` spans all). Weights must satisfy `0 < weight <= 100`. Unknown fields, out-of-range weights, type-incompatible fields, and `fields` combined with `ranking_profile="semantic"` are rejected, since the server would otherwise silently drop, cap, or ignore them.) |
| `get_hypothesis(hypothesis_id_or_url, view="context")` | `view="context"` → `GET /api/v1/context/hypothesis/{hypothesis_id}?view=compact`; `view="full"` → `GET /api/v1/hypotheses/{hypothesis_id}` |
| `get_direction(cluster_id_or_url, view="context")` | `view="context"` → `GET /api/v1/context/direction/{cluster_id}?view=compact`; `view="full"` → `GET /api/v1/clusters/{cluster_id}` |
| `get_direction_papers(cluster_id_or_url, page, limit, view="compact")` | `GET /api/v1/clusters/{cluster_id}/papers?view=compact` (default) or `?view=complete` |
| `get_paper(artifact_id_or_url, view="context", figure_limit=None, include_resources=True, offset=0, max_chars=None, query="")` | `view="context"` → `GET /api/v1/context/paper/{artifact_id}?view=compact` (`&figure_limit=N` when set); `view="full"` → `GET /api/v1/papers/{artifact_id}`; `view="preview"` → `…/preview`; `view="blog"` → `…/blog`; `view="figures"` → `…/figures`; `view="concepts"` → `…/concepts`; `view="neighbors"` → `…/neighbors`; `view="fulltext"` → `…/fulltext?offset=&max_chars=&q=`; `view="benchmarks"` → `…/benchmarks`; context and full send `include_resources`. A Work page URL (`/work/<name>`, `/work/<slug>/wrk_…`) or bare `wrk_…` id is read through `GET /api/v1/context/work/{work_id_or_name}` first |
| `get_resource(resource_id_or_url, task, metric, split, regime, role, provenance, query, sort, limit, offset)` | `GET /api/v1/resources/{resource_id}`; for a benchmark, `GET /api/v1/benchmarks/{id_or_name}` |
| `search_conference_schedule(…, view="search")` | `view="search"` → `GET /api/v1/venues/{vkey}/{year}/schedule`; `view="program"` → `…/program` |
| `get_author_papers(author_id_or_url, limit=50, offset=0)` | `GET /api/v1/authors/{author_id}/papers` |
| `get_author_directions(author_id_or_url, limit=50, offset=0)` | `GET /api/v1/authors/{author_id}/directions` |
| `get_author_context(author_id_or_url, view="context", include_neighbors=false)` | `view="context"` → `GET /api/v1/context/author/{author_id}?view=compact`; `view="full"` → `GET /api/v1/context/author/{author_id}` (`include_neighbors=true` explicitly requests similar authors) |
| `get_author_neighbors(author_id_or_url, limit=8, offset=0)` | `GET /api/v1/authors/{author_id}/neighbors` |
| `get_venue_context(venue_key_or_url, year, view="context")` | `view="context"` → `GET /api/v1/context/venue/{vkey}[/{year}]?view=compact`; `view="full"` → same route without `view` |
| `get_institution_context(institution_key_or_url, view="context")` | `view="context"` → `GET /api/v1/context/institution/{ikey}?view=compact`; `view="full"` → same route without `view` |
| `get_institution_authors(institution_key_or_url, limit=50, offset=0)` | `GET /api/v1/institutions/{ikey}/authors` |
| `submit_lacuna_note(subject, content, task_context="")` | `POST /api/v1/notes` |

For id-or-URL arguments, pass either the raw id returned by `search_lacuna` or the corresponding Lacuna page URL. The MCP normalizes Lacuna-relative `url` and `*_url` fields to absolute URLs, and it also absolutifies Lacuna links (including `/resource/...` pages) inside fields named `summary_markdown`, `article_markdown`, `markdown`, `content`, or `description`.

`get_author_context` is bounded server-side in both views. The default compact view returns a curated briefing; `view="full"` returns the larger complete shape with embedded collections capped at 100. Use `get_author_papers` and `get_author_directions` rather than trying to page embedded context collections.

Search requests are capped at 50 results per call, and direction-paper page
requests are capped at 100 results per call.
In `search_lacuna`, `date_from` and `date_to` are inclusive publication-date
bounds. Accepted formats are `YYYY`, `YYYY-MM`, and `YYYY-MM-DD`; for example,
`date_from="2020", date_to="2022-03"` includes papers from January 1, 2020
through March 31, 2022.

`search_lacuna` exposes these ranking profiles:

- `default` / `lexical`
  The default profile for all searches. With `search_type="paper"`, `sort="relevance"`, and `fields` unset, it uses the server's production lexical+semantic ranker with graceful fallback. The MCP's default `search_type="all"` uses the server's default lexical ranking instead.
- `semantic`
  Use for embedding-based paper retrieval. The semantic query omits the normal lexical ranking leg, but the server can still overlay exact-title lexical matches. Only supported for `paper` and `all` searches (only papers have semantic embeddings), and not with `resource_kind`/`provider` filters.
- `bm25_title_abstract` / `bm25`
  Use for lexical matching constrained to title and abstract. Rejected for `author` and `institution` searches (those records have no title or abstract fields).

All searches use the server default unless `ranking_profile` is provided. The MCP rejects unsupported profile/type combinations because the server would otherwise fall back to substring search and silently ignore the requested ranking profile.

`sort` accepts `relevance` (default), `year_desc`, and `year_asc`. Year sorts cannot be combined with `ranking_profile="semantic"` — the server would silently ignore the sort — so the MCP rejects that combination; for recent-and-relevant queries, keep semantic ranking and constrain recency with `date_from`/`date_to` instead.

## Environment variables

- `LACUNA_SITE_URL`
  Defaults to `https://lacuna.tiptreesystems.com`
- `LACUNA_MCP_TIMEOUT`
  Defaults to `30`
- `LACUNA_MCP_MAX_RETRIES`
  Defaults to `2`; applies to timeouts, transport errors, and HTTP `429`, `502`, `503`, and `504` responses.
- `LACUNA_MCP_USER_AGENT`
  Defaults to `lacuna-research-mcp/{package_version}`
- `LACUNA_MCP_BEARER_TOKEN`
  Optional bearer token sent as `Authorization: Bearer ...` for private Lacuna deployments.
- `LACUNA_MCP_CLIENT_TOKEN`
  Optional token sent as `X-Lacuna-Client-Token` to identify a hosted MCP server to Lacuna for its own search rate limit.
- `LACUNA_MCP_LOG_LEVEL`
  Defaults to `WARNING` (one of `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). The default keeps normal operation quiet; lower it only for debugging, since `INFO`/`DEBUG` let the HTTP client log full request URLs — including the search query string — to stderr, which some MCP hosts retain.

Environment variables are read once when the MCP server is created, or on the first direct tool/API call if the module is imported without calling `create_mcp()`.

## Implementation layout

The server is a thin MCP adapter over Lacuna's HTTP API. The implementation is split by responsibility:

- `lacuna_research_mcp/server.py`
  MCPServer app creation, tool registration, lifespan cleanup, and the `lacuna-research-mcp` CLI entrypoint.
- `lacuna_research_mcp/tools.py`
  MCP tool functions. Each tool normalizes its inputs, calls the matching Lacuna API endpoint through the shared client helpers, and returns JSON-compatible data.
- `lacuna_research_mcp/client.py`
  Runtime HTTP access to Lacuna: the event-loop-bound `httpx.AsyncClient`, retry handling, error wrapping, JSON parsing, URL normalization on responses, and `api_get`/`api_object`/`api_payload`/`api_post`.
- `lacuna_research_mcp/config.py`
  Runtime constants, `RuntimeConfig`, package user-agent construction, and environment parsing.
- `lacuna_research_mcp/ids.py`
  Helpers that accept either raw ids or Lacuna page URLs and extract safe API path segments.
- `lacuna_research_mcp/normalize.py`
  Response post-processing for relative Lacuna URLs and markdown links.
- `lacuna_research_mcp/errors.py`
  User-facing exception type for Lacuna API access failures.

## Notes

- `get_paper` and `get_direction` default to `view="context"`. These context views request Lacuna's compact agent-oriented payloads by default to keep MCP responses small. Paper context includes `summary_markdown` when available (otherwise `abstract`), authors, and figures; direction context includes `summary_markdown`, capped papers/authors/related directions, and truncation markers. Use `view="full"` when you need the raw metadata, and the other paper views (`preview`, `blog`, `figures`, `concepts`, `neighbors`) when you want one isolated sub-resource.
- An explicit relevance-sorted paper search with no custom `fields` defaults to the server's production lexical+semantic ranker. Set `ranking_profile="semantic"` for embedding-based retrieval (with a possible exact-title overlay) or `"bm25_title_abstract"` for title-and-abstract lexical matching.
- Most detail tools accept either the id returned by search or the corresponding Lacuna URL.
- Relative Lacuna URLs in `url`/`*_url` response fields and fields named `summary_markdown`, `article_markdown`, `markdown`, `content`, or `description` are normalized to absolute URLs.
- Venue and institution keys are opaque hashes (for example `d7bf22905bd6`), never human-readable names like `icml`. Find the key with `search_lacuna(search_type="venue")` first, or pass a `/venue/...` page URL.

## Citation

If you find our work helpful, feel free to cite the papers behind Lacuna's research-proposal generation and research map.

**Research-proposal generation — The Alien Space of Science**

```bibtex
@inproceedings{artiles2026alien,
  title     = {The Alien Space of Science: Sampling Coherent but Cognitively Unavailable Research Directions},
  author    = {Artiles, Alejandro H. and Weiss, Martin and Brinkmann, Levin and Rahwan, Iyad and Sch{\"o}lkopf, Bernhard and Pal, Christopher and Larochelle, Hugo and Goyal, Anirudh and Rahaman, Nasim},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  eprint    = {2603.01092},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2603.01092}
}
```

**Research map — Lacuna**

```bibtex
@misc{weiss2026lacunaresearchmapmachine,
  title         = {Lacuna: A Research Map for Machine Learning},
  author        = {Martin Weiss and Miles Q. Li and Alejandro H. Artiles and Yacine Mkhinini and Chris Pal and Hugo Larochelle and Nasim Rahaman},
  year          = {2026},
  eprint        = {2606.26246},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DL},
  url           = {https://arxiv.org/abs/2606.26246}
}
```

## License

MIT. See [LICENSE](https://github.com/tiptreesystems/lacuna-research-mcp/blob/main/LICENSE).
