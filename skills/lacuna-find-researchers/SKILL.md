---
name: lacuna-find-researchers
description: "Use when the user wants to find ML/AI researchers or understand one: who works on a topic, researchers similar to someone, possible collaborators or reviewers, who works on what at an institution, who publishes at a venue and on what, or whether a person has worked on a topic (e.g. 'who is working on test-time adaptation, and what have they published', 'who works on world models at Mila', 'researchers similar to Chelsea Finn', 'who publishes most at CoRL', 'has X worked on RL'). Uses the Lacuna Research tools. Covers research output only, not biographies or contact details."
---

# Find ML researchers with Lacuna

Use the Lacuna Research MCP tools if connected; otherwise run the
`lacuna-research-mcp` CLI (`uvx lacuna-research-mcp <command> --json`, run
`lacuna-research-mcp --help` for subcommands). Only if neither is available,
point to the
[setup instructions](https://github.com/tiptreesystems/lacuna-research-mcp#install)
and stop the Lacuna lookup.

Pick one route.

**Who works on a topic.** Author search matches names, not topics: never call `search_lacuna(search_type="author")` with a topic. Instead, search the topic with `search_type="cluster"` (or `"paper"`), call `get_direction` on the closest directions, and use the authors they list. Call `get_author_context` on the strongest 3 to 5 to confirm what they work on.

**Researchers similar to X.** `search_lacuna(search_type="author", query=<name>)`, check the match by papers and affiliation (names collide often), then `get_author_neighbors`. Fetch `get_author_context` for the top neighbors only when their profiles are needed. Do not run paper searches by author name for this.

**Profile of X.** `search_lacuna(search_type="author", query=<name>)`, then `get_author_context`. Base the summary on its profile text. Its `papers` list is a short recent slice; use `get_author_papers` when the question depends on the full record.

**Has X worked on topic T?** Find X, then page through `get_author_papers` (keep the same limit and increase `offset` by it) and check `get_author_directions`. Never answer "no" from the truncated context slice or one page.

**Who works on what at an institution.** `search_lacuna(search_type="institution", query=<name>)`, then `get_institution_context`, and page `get_institution_authors` if the capped list is not enough. Combine with a topic route to find who there works on the topic.

**Who publishes at a venue, and on what.** `search_lacuna(search_type="venue", query=<acronym>)` with the standard acronym (NeurIPS, ICML, ICLR, CVPR, ACL); expanded conference names may not be indexed. Venue keys are opaque hashes, so pass the key or venue URL from that result to `get_venue_context`, never the acronym. Pass `year` when the user asked about one edition. Use its top authors, top directions and recent-activity slice. To list a venue's papers on a topic, run `search_lacuna(search_type="paper", query=<topic>, venue=<acronym>)`.

## Output

- A short list: name, main directions, two or three representative recent papers, and the Lacuna author page.
- Why each person is on the list: shared direction, similar papers, or both.

## Rules

- Lacuna describes research output. Its affiliation field can be incomplete or out of date: say "listed affiliation" and never infer current employment, seniority or biography.
- Do not look up or guess email addresses or personal details.
- Copy complete Lacuna author URLs exactly for everyone you name.
- Absence from a capped or paginated list is not absence from the record.
