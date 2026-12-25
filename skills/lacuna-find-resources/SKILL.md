---
name: lacuna-find-resources
description: "Use when the user wants code, datasets, models, benchmarks or demos from ML/AI research: the GitHub repository or Hugging Face model for a paper, datasets or benchmarks for a task, open implementations of a method, or which papers use a given dataset or codebase (e.g. 'is there code or a Hugging Face model for this paper', 'benchmark datasets for long-context QA', 'which papers use the DROID dataset'). Uses the Lacuna Research tools. Covers GitHub, Hugging Face and Zenodo resources that Lacuna has linked to a paper."
---

# Find code, datasets and models with Lacuna

Use the Lacuna Research MCP tools if connected; otherwise run the
`lacuna-research-mcp` CLI (`uvx lacuna-research-mcp <command> --json`, run
`lacuna-research-mcp --help` for subcommands). Only if neither is available,
point to the
[setup instructions](https://github.com/tiptreesystems/lacuna-research-mcp#install)
and stop the Lacuna lookup.

Lacuna links papers to their resources: GitHub repositories, Hugging Face datasets and models, Zenodo records, benchmarks, and demos. Each resource has a Lacuna page that lists the papers linked to it and how they relate to it (for example `official_code_for` or `dataset_for`).

Pick one route.

**Resources for a paper.** Pass an arXiv ID, DOI, arXiv/DOI/OpenReview/Lacuna URL, or artifact ID (`art_...`) directly to `get_paper`. With only a title, run one `search_lacuna(search_type="paper", query=<exact title>)` first, then call `get_paper` on the matching result's id. The default `view="context"` lists linked resources. Call `get_resource` on the ones the user asked about for the summary, license, provider metrics, and README excerpt (or `view="readme"` / `view="tree"` / `view="file"` / `view="search"` when needed). Do not run a resource search for a paper you have already fetched.

**A known repository, model, dataset, or benchmark.** Pass a GitHub or Hugging Face `owner/repo` slug, repository/dataset URL, or benchmark name directly to `get_resource`. If provenance (`publications`) is the goal and direct lookup returns no linked papers, also run `search_lacuna(search_type="resource", query=<owner/repo or name>)` to check for an older renamed alias record that holds the paper links. For benchmark discovery by task or modality, call `search_benchmarks`.

**Resources for a topic, task or method.** Call `search_lacuna(search_type="resource", query=<topic>)`. Narrow with `resource_kind` (`codebase`, `dataset`, `model`, `demo`, or `benchmark`; one value or a list) and `provider` (`github`, `huggingface`, or `zenodo`) when the user asked for one kind or host. Resource search takes no date bounds, venue filter, or year sorting; leave those out. Run at most three resource searches: the topic, then one or two clearly different angles. Do not loop on paraphrases, and report what Lacuna has linked.

**Papers that use a resource.** Resolve the resource with `get_resource` (directly by `owner/repo` slug/URL, or after `search_lacuna(search_type="resource", query=<name>)` and verifying the external URL) and read `publications`. Each entry gives the paper and its relationship to the resource. Call `get_paper` on a publication only when the user needs what that paper reported.

## Output

- For each resource: name, kind, host, what it is in one line, the license when given, its external URL and its Lacuna page.
- The paper or papers it is linked to, with Lacuna links, and the relationship (official code, dataset introduced by, dataset used by).
- When several resources match, a short table, and which one is the official release if the payload says so.

## Rules

- Lacuna lists a resource only when it has linked it to a paper. No linked resource means "none linked in Lacuna", not "no code exists"; say so and suggest checking the paper itself.
- Take license, size and metrics from the `get_resource` payload. Never guess them from the name.
- Reported results come from the paper (`get_paper`), not from a resource's README excerpt.
- Copy complete Lacuna URLs and external URLs exactly; never shorten or invent a repository, dataset or model name.
- `linked_paper_count` and `publications` can be capped. Absence from a capped list is not absence from the record.
