---
name: lacuna-sota-table
description: "Build an audited ML benchmark leaderboard or baseline comparison table with Lacuna: filter by parameter scale, split, or evaluation regime, attach verbatim source quotes from each paper, and link official GitHub code or Hugging Face models. Use when a user asks for SOTA numbers, reproducible baselines, or a comparison table on an ML benchmark."
---

# Build an audited ML SOTA table with Lacuna

Use the Lacuna Research MCP tools if connected; otherwise run the
`lacuna-research-mcp` CLI (`uvx lacuna-research-mcp <command> --json`, run
`lacuna-research-mcp --help` for subcommands). Only if neither is available,
point to the
[setup instructions](https://github.com/tiptreesystems/lacuna-research-mcp#install)
and stop the Lacuna lookup.

## Workflow

1. **Resolve the benchmark.** If the user named a known benchmark (`gsm8k`, `aime-2025`, `IN-1K`, `MS-COCO`), call `get_resource` with its name directly. Otherwise call `search_benchmarks(query=..., task=..., modality=..., reproducible_only=...)` first and pick the matching benchmark ID or slug.
2. **Filter within one comparable cohort.** Pass `metric`, `split`, `regime`, `max_params_b`, and `exclude_tool_assisted=True` (when comparing base or single-sample models) to `get_resource`. Inspect `leaderboards[]` and keep numbers from the same metric, split, and regime in one table; never silently mix 0-shot, majority-voting, or tool-assisted runs with standard evaluations.
3. **Audit the top papers.** For the 3 to 6 papers you put in the table, call `get_paper(artifact_id_or_url=..., view="benchmarks")` to check verbatim `source_quote` strings, `protocol_compute`, and `reproducibility` metadata, and call `get_paper(artifact_id_or_url=..., view="context", figure_limit=0)` if you need linked GitHub repositories or Hugging Face weights/datasets not already in the leaderboard row.
4. **Verify outliers.** If a top score looks anomalous or uses an unusual protocol, call `get_paper(..., view="fulltext", query="<benchmark or table>")` to check the exact evaluation setup.

## Output

- One line stating the benchmark, metric, split, regime, and active filters (such as parameter cap or tool-assisted exclusion).
- A comparison table with columns: **Method**, **Score**, **Params / Regime**, **Paper (year + Lacuna URL)**, **Code / Weights**, and **Protocol note or verbatim quote**.
- A short caveats section flagging differences in prompt budget, fine-tuning vs. zero-shot, or missing code links.

## Rules

- Report numbers only from the returned Lacuna payloads; attribute each number to its paper and copy the complete Lacuna URL exactly.
- Do not infer model parameter counts, hardware, or code availability when absent from the payload.
- Absence of a paper or score from the filtered leaderboard means it was not in the returned cohort, not that no stronger result exists.
