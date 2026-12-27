---
name: lacuna-paper-context
description: "Use when the user gives an ML/AI paper (arXiv ID or URL, DOI, OpenReview link, Lacuna link, or title) and wants it explained, summarized, placed in context, compared to related work, or wants its figures, benchmark scores, full text excerpts, or other versions (e.g. 'what is 2603.01092 about', 'explain this paper', 'what is this paper related to', 'show me the figures from this paper'). For a paper's code, datasets or models alone, use lacuna-find-resources. Uses the Lacuna Research tools."
---

# Read an ML paper in context with Lacuna

Use the Lacuna Research MCP tools if connected; otherwise run the
`lacuna-research-mcp` CLI (`uvx lacuna-research-mcp <command> --json`, run
`lacuna-research-mcp --help` for subcommands). Only if neither is available,
point to the
[setup instructions](https://github.com/tiptreesystems/lacuna-research-mcp#install)
and stop the Lacuna lookup.

## Workflow

1. **Find it once.** `get_paper` accepts an arXiv ID, DOI, arXiv/DOI/OpenReview/Lacuna URL, or artifact ID (`art_...`) directly. With only a title, run one `search_lacuna(search_type="paper", query=<exact title>)` with no extra keywords, then call `get_paper` on the matching result's id and do not search again.
2. **Read the compact context first.** `get_paper` with the default `view="context"` gives the summary, authors, venue, figure preview, other versions, and linked resources. Ask for one more specific view only if the context is not enough: `view="fulltext"` (with `query="..."` for targeted excerpts or CC-licensed full text), `view="benchmarks"` for paper-reported scores and verbatim quotes, `view="concepts"` for key concepts, `view="neighbors"` for related papers, `view="blog"` for the longer summary, or `view="figures"` for all figures. Do not request several views speculatively.
3. **Place it.** Use the paper's directions and neighbors from those payloads. Do not run a direction search after fetching the paper; call `get_direction` on its main direction only if you need to describe that line of work.
4. **Code, datasets and models.** If asked, list the linked resources (GitHub, Hugging Face, Zenodo) and call `get_resource` on the main one. When resources are the whole question, or the user wants them for a topic and not one paper, use `lacuna-find-resources`.
5. **Other versions.** To read another version (workshop vs. conference, revisions), call `get_paper` with that version's id from the returned version list.

## Output

- What the paper does: problem, approach, main result, in two or three sentences.
- The figures or benchmark scores the user asked about, each with its caption/URL or source quote from the payload.
- Where it sits: its direction(s) and closest related papers, and what it changes relative to them.
- Versions, code, datasets and models, when present.
- Lacuna links for the paper, its direction and every related paper mentioned.

## Rules

- Use the paper's own claims for results; mark Lacuna's generated summary as a summary.
- Copy complete Lacuna URLs exactly; never shorten or invent URLs or arXiv IDs.
- If the paper is not in Lacuna, say so and use other sources.
