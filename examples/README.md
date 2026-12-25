# Examples for Lacuna Research MCP

Self-contained retrieval workflows that call Lacuna's public, read-only MCP endpoint
(`https://lacuna.tiptreesystems.com/api/mcp`). Neither example requires a Lacuna
account or a model API key.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone this
repository, and run from its root.

## 1. Audited SOTA leaderboard table (`sota_table.py`)

Query an ML benchmark leaderboard with parameter-scale and regime filters, then
inspect the top papers for verbatim table quotes, compute details, and linked
GitHub repositories or Hugging Face models:

```bash
uv run examples/sota_table.py
```

Customize the benchmark, parameter cap, or output format:

```bash
uv run examples/sota_table.py \
  --benchmark gsm8k --max-params-b 8 --max-papers 3 --format markdown
```

Use `--include-tool-assisted` to keep tool-integrated or multi-sample search runs,
or `--no-max-params` to remove the parameter cap. An agent can run the same
workflow interactively with the [SOTA table skill](../skills/lacuna-sota-table/SKILL.md).

## 2. Trace code to papers (`code_to_paper.py` & `code_to_paper.ipynb`)

Find the research behind a public ML repository and keep the source trail.
The example searches Lacuna for a code resource, checks its identity, follows
its recorded publication links, and returns paper and source URLs:

```bash
uv run examples/code_to_paper.py
```

To trace another repository, set both its identity and search query:

```bash
uv run examples/code_to_paper.py \
  --repository Dao-AILab/flash-attention --query FlashAttention --max-papers 3
```

The default example returns the recorded `official_code_for` link to
*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*.
The JSON includes the tool calls, retrieval time, resource collection timestamp,
Lacuna URLs, relationship evidence, and original paper links. Results can change
as the corpus is updated.

### Work through the tutorial notebook

Open [code_to_paper.ipynb](code_to_paper.ipynb) in Jupyter or your editor's notebook
view. Run the cells from top to bottom. The notebook is self-contained and includes
an architecture diagram, a paper-search baseline, failure cases, and an exercise.

An agent can use the same MCP tools with the
[code-to-paper skill](../skills/lacuna-code-to-paper/SKILL.md).

## What to check

- Confirm repository identity before following a result. `code_to_paper.py` stops on
  missing or ambiguous matches instead of selecting the highest-ranked result.
- Keep benchmark comparisons within the same metric, split, and evaluation regime.
  Inspect original sources before making a claim about an implementation or score.
- Treat an empty result as missing evidence. It does not prove that a repository
  has no associated papers or that no stronger baseline exists.
- Use public names and identifiers. These examples do not read or upload local code.

See the [MCP server](https://github.com/tiptreesystems/lacuna-research-mcp) for
installation instructions, the full skill catalog, and the tool reference.
