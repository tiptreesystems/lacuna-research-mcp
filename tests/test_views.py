from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from lacuna_research_mcp.views import card_html


def _extract_card_module_script() -> str:
    html = card_html()
    scripts = re.findall(r'<script type="module">(.*?)</script>', html, flags=re.DOTALL)
    assert len(scripts) == 2
    return scripts[1]


def test_card_html_wires_clickable_title_figures_utm_and_fulltext_upgrade() -> None:
    html = card_html()
    assert "/* LACUNA_CARD_CONFIG */" in html
    assert 'u.searchParams.set("utm_source", CARD_CONFIG?.source || "mcp_card")' in html
    assert 'u.searchParams.set("utm_medium", "mcp_card")' in html
    assert "utm_campaign=" not in html
    assert 'image.classList.add("clickable")' in html
    assert '$("title").replaceChildren(linkNode(card.title, titleTarget, "title"))' in html
    assert "Open paper, figures & code on Lacuna ↗" in html
    assert "Compare ${count(payload.metrics.scores" in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_card_script_behavior_in_node() -> None:
    script = _extract_card_module_script()
    # Replace top-level await app.connect() and run against a tiny DOM stub in Node.
    harness = f"""
const opened = [];
const serverCalls = [];
class El {{
  constructor(tag) {{
    this.tag = tag;
    this.textContent = "";
    this.hidden = false;
    this.href = "";
    this.src = "";
    this.alt = "";
    this.className = "";
    this.children = [];
    this.style = {{ setProperty() {{}} }};
    this.classList = {{
      _set: new Set(),
      add(c) {{ this._set.add(c); }},
      toggle(c, on) {{ on ? this._set.add(c) : this._set.delete(c); }},
      has(c) {{ return this._set.has(c); }},
    }};
  }}
  append(...nodes) {{ this.children.push(...nodes); }}
  replaceChildren(...nodes) {{ this.children = [...nodes]; }}
  remove() {{}}
}}
const byId = new Map();
for (const id of [
  "loading", "deck-tabs", "entity", "photo", "title", "byline", "summary",
  "figures", "short-list", "actions", "open", "open-secondary", "expand",
  "article", "more-figures", "full-list",
]) byId.set(id, new El("div"));

globalThis.document = {{
  body: new El("body"),
  getElementById(id) {{ return byId.get(id); }},
  createElement(tag) {{ return new El(tag); }},
  createTextNode(t) {{ return {{ textContent: t }}; }},
}};

let appInstance = null;
globalThis.LacunaCardClient = {{
  applyDocumentTheme() {{}},
  applyHostFonts() {{}},
  applyHostStyleVariables() {{}},
  App: class {{
    constructor() {{ appInstance = this; }}
    async connect() {{}}
    getHostContext() {{ return {{ displayMode: "inline", availableDisplayModes: ["inline", "fullscreen"] }}; }}
    getHostCapabilities() {{ return {{ serverTools: true }}; }}
    openLink(arg) {{ opened.push(arg.url); }}
    async callServerTool(req) {{
      serverCalls.push(req);
      return {{
        structuredContent: {{
          id: "art_flash",
          artifact_id: "art_flash",
          title: "FlashAttention",
          url: "https://lacuna.tiptreesystems.com/work/flashattention",
          summary_markdown: "# FlashAttention\\n\\nIO-aware exact attention.\\n\\nSecond paragraph.",
          figures_total: 13,
          figures: [{{ url: "https://media.lacuna.tiptreesystems.com/fig1.png", kind: "figure", caption: "Speedup" }}],
          implementations: {{ official_code: [{{ url: "https://github.com/Dao-AILab/flash-attention" }}] }},
          resources: [{{ id: "art_r1" }}],
          benchmarks: [{{ name: "LRA" }}],
        }},
      }};
    }}
  }},
}};

const run = async () => {{
{script}

  // 1. view="fulltext" payload starts with excerpt + triggers upgradePreview -> full card
  appInstance.ontoolresult({{
    structuredContent: {{
      artifact_id: "art_flash",
      paper: {{
        id: "art_flash",
        title: "FlashAttention",
        url: "https://lacuna.tiptreesystems.com/work/flashattention",
      }},
      total_chars: 42000,
      text: "\\\\section{{Method}} Tiling splits QKV into SRAM blocks.",
    }},
  }});
  await new Promise((r) => setTimeout(r, 10));

  const upgradedOpenText = byId.get("open").textContent;
  const upgradedSecondaryText = byId.get("open-secondary").textContent;
  const titleLink = byId.get("title").children[0];
  byId.get("open").onclick();
  titleLink.onclick({{ preventDefault() {{}} }});
  const figImg = byId.get("figures").children[0].children[0];
  figImg.onclick();

  // 2. Benchmark card dynamic CTA + existing utm_source preserved
  appInstance.ontoolresult({{
    structuredContent: {{
      kind: "benchmark",
      title: "GSM8K",
      url: "https://lacuna.tiptreesystems.com/benchmark/gsm8k?utm_source=claude&utm_medium=mcp",
      metrics: {{ papers: 1340, scores: 2990 }},
      leaderboards: [],
      publications: [],
    }},
  }});
  const bmkOpenText = byId.get("open").textContent;
  const bmkSecondaryText = byId.get("open-secondary").textContent;
  byId.get("open").onclick();

  console.log(JSON.stringify({{
    serverCalls,
    upgradedOpenText,
    upgradedSecondaryText,
    bmkOpenText,
    bmkSecondaryText,
    opened,
    figClickable: figImg.classList.has("clickable"),
  }}));
}};
run().catch((err) => {{ console.error(err); process.exit(1); }});
"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", harness],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["serverCalls"] == [
        {"name": "get_paper", "arguments": {"artifact_id_or_url": "art_flash"}}
    ]
    assert out["upgradedOpenText"] == "Compare benchmark results ↗"
    assert out["upgradedSecondaryText"] == "Check the code implementation ↗"
    assert out["bmkOpenText"] == "Compare top open models ↗"
    assert out["bmkSecondaryText"] == "Check evaluation caveats ↗"
    assert out["figClickable"] is True
    assert out["opened"][0].startswith(
        "https://lacuna.tiptreesystems.com/work/flashattention?ask=1&"
    )
    assert "starter=results" in out["opened"][0]
    assert "ask_q=" in out["opened"][0]
    assert "utm_source=mcp_card&utm_medium=mcp_card" in out["opened"][0]
    assert out["opened"][1] == (
        "https://lacuna.tiptreesystems.com/work/flashattention?utm_source=mcp_card&utm_medium=mcp_card"
    )
    assert out["opened"][2] == (
        "https://lacuna.tiptreesystems.com/work/flashattention?utm_source=mcp_card&utm_medium=mcp_card"
    )
    assert out["opened"][3].startswith(
        "https://lacuna.tiptreesystems.com/benchmark/gsm8k?utm_source=claude&utm_medium=mcp_card&ask=1&"
    )
    assert "starter=open_weights" in out["opened"][3]
    assert "ask_q=" in out["opened"][3]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_search_card_and_cta_arm_b_in_node() -> None:
    base_script = _extract_card_module_script()

    def run_with_config(config_json: str | None) -> dict:
        script = base_script
        if config_json is not None:
            script = script.replace(
                "/* LACUNA_CARD_CONFIG */",
                f"globalThis.__LACUNA_CARD_CONFIG = {config_json};",
                1,
            )
        harness = f"""
const opened = [];
class El {{
  constructor(tag) {{
    this.tag = tag;
    this.textContent = "";
    this.hidden = false;
    this.href = "";
    this.src = "";
    this.alt = "";
    this.className = "";
    this.children = [];
    this.style = {{ setProperty() {{}} }};
    this.classList = {{
      _set: new Set(),
      add(c) {{ this._set.add(c); }},
      toggle(c, on) {{ on ? this._set.add(c) : this._set.delete(c); }},
      has(c) {{ return this._set.has(c); }},
    }};
  }}
  append(...nodes) {{ this.children.push(...nodes); }}
  replaceChildren(...nodes) {{ this.children = [...nodes]; }}
  remove() {{}}
}}
const byId = new Map();
for (const id of [
  "loading", "deck-tabs", "entity", "photo", "title", "byline", "summary",
  "figures", "short-list", "actions", "open", "open-secondary", "expand",
  "article", "more-figures", "full-list",
]) byId.set(id, new El("div"));

globalThis.document = {{
  body: new El("body"),
  getElementById(id) {{ return byId.get(id); }},
  createElement(tag) {{ return new El(tag); }},
  createTextNode(t) {{ return {{ textContent: t }}; }},
}};

let appInstance = null;
globalThis.LacunaCardClient = {{
  applyDocumentTheme() {{}},
  applyHostFonts() {{}},
  applyHostStyleVariables() {{}},
  App: class {{
    constructor() {{ appInstance = this; }}
    async connect() {{}}
    getHostContext() {{ return {{ displayMode: "inline", availableDisplayModes: ["inline", "fullscreen"] }}; }}
    getHostCapabilities() {{ return {{ serverTools: false }}; }}
    openLink(arg) {{ opened.push(arg.url); }}
  }},
}};

const run = async () => {{
{script}

  // 1. Paper search payload with 4 items (must render 3 compact rows inline)
  appInstance.ontoolresult({{
    structuredContent: {{
      query: "reward hacking verifiable rewards",
      search_type: "paper",
      total_results: 291,
      results: [
        {{
          type: "paper",
          title: "Reward Hacking in RLVR",
          venue: "icml",
          year: 2026,
          on_lacuna: {{ summary: "technical summary, 5 extracted figures, official code" }},
          url: "https://lacuna.tiptreesystems.com/work/rlvr-1?utm_source=claude&utm_medium=mcp&utm_content=search_lacuna&utm_campaign=si1_c",
        }},
        {{ type: "paper", title: "Paper Two", year: 2026, url: "https://lacuna.tiptreesystems.com/work/p2" }},
        {{ type: "paper", title: "Paper Three", year: 2025, url: "https://lacuna.tiptreesystems.com/work/p3" }},
        {{ type: "paper", title: "Paper Four", year: 2025, url: "https://lacuna.tiptreesystems.com/work/p4" }},
      ],
    }},
  }});
  const searchTitle = byId.get("title").children[0].textContent;
  const searchByline = byId.get("byline").textContent;
  const searchPrimary = byId.get("open").textContent;
  const searchSecondary = byId.get("open-secondary").textContent;
  const searchSecondaryHidden = byId.get("open-secondary").hidden;
  const listNode = byId.get("short-list").children[0];
  const ulNode = listNode.children[1];
  const inlineRowCount = ulNode.children.length;
  const firstRowNote = ulNode.children[0].children[1].textContent;
  byId.get("open").onclick();
  byId.get("open-secondary").onclick();
  ulNode.children[0].children[0].onclick({{ preventDefault() {{}} }});

  // 2. Resource search maps search_type=resource -> view=artifacts
  appInstance.ontoolresult({{
    structuredContent: {{
      query: "flash attention",
      search_type: "resource",
      total_results: 12,
      results: [
        {{ type: "resource", name: "Dao-AILab/flash-attention", url: "https://lacuna.tiptreesystems.com/artifact/art_1" }},
      ],
    }},
  }});
  const resPrimary = byId.get("open").textContent;
  byId.get("open").onclick();

  // 3. Single paper card
  appInstance.ontoolresult({{
    structuredContent: {{
      id: "art_flash",
      title: "FlashAttention",
      url: "https://lacuna.tiptreesystems.com/work/flashattention?utm_source=claude&utm_medium=mcp&utm_content=get_paper&utm_campaign=si1_c",
      summary_markdown: "# FlashAttention\\n\\nIO-aware exact attention.",
      figures_total: 4,
      figures: [],
    }},
  }});
  const paperPrimary = byId.get("open").textContent;
  const paperSecondary = byId.get("open-secondary").textContent;
  const paperSecondaryHidden = byId.get("open-secondary").hidden;
  byId.get("open").onclick();
  if (!paperSecondaryHidden) byId.get("open-secondary").onclick();

  console.log(JSON.stringify({{
    searchTitle, searchByline, searchPrimary, searchSecondary, searchSecondaryHidden,
    inlineRowCount, firstRowNote, resPrimary,
    paperPrimary, paperSecondary, paperSecondaryHidden,
    opened,
  }}));
}};
run().catch((err) => {{ console.error(err); process.exit(1); }});
"""
        node_bin = shutil.which("node")
        assert node_bin is not None
        proc = subprocess.run(  # noqa: S603
            [node_bin, "--input-type=module", "-e", harness],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())

    # Arm A (browse-first, legacy cq=a)
    out_a = run_with_config(
        json.dumps(
            {"source": "claude", "cb": "a", "cq": "a", "campaign": "si1_c", "term": "sc1_b_cb1_a"}
        )
    )
    assert out_a["searchTitle"] == "Search results"
    assert out_a["searchByline"] == "291 matches for “reward hacking verifiable rewards”"
    assert out_a["inlineRowCount"] == 3
    assert "ICML 2026" in out_a["firstRowNote"]
    assert "5 extracted figures" in out_a["firstRowNote"]
    assert out_a["searchPrimary"] == "See all 291 results ↗"
    assert out_a["searchSecondary"] == "Ask questions about these papers ↗"
    assert out_a["searchSecondaryHidden"] is False
    assert out_a["paperPrimary"] == "Explore 4 figures on Lacuna ↗"
    assert out_a["paperSecondaryHidden"] is True
    assert "view=papers" in out_a["opened"][0]
    assert "ask=1" not in out_a["opened"][0]
    assert "utm_term=sc1_b_cb1_a_primary" in out_a["opened"][0]
    assert "utm_content=search_lacuna" in out_a["opened"][0]
    assert "ask=1" in out_a["opened"][1]
    assert "utm_term=sc1_b_cb1_a_secondary" in out_a["opened"][1]
    assert "utm_term=sc1_b_cb1_a_row" in out_a["opened"][2]
    assert "view=artifacts" in out_a["opened"][3]

    # Arm B (ask-first, legacy cq=a)
    out_b = run_with_config(
        json.dumps(
            {"source": "claude", "cb": "b", "cq": "a", "campaign": "si1_c", "term": "sc1_b_cb1_b"}
        )
    )
    assert out_b["searchTitle"] == "Search results"
    assert out_b["searchPrimary"] == "Ask questions about these papers ↗"
    assert out_b["searchSecondary"] == "See all 291 results ↗"
    assert out_b["resPrimary"] == "Ask questions about these resources ↗"
    assert out_b["paperPrimary"] == "Ask questions about this paper ↗"
    assert out_b["paperSecondary"] == "Explore 4 figures on Lacuna ↗"
    assert out_b["paperSecondaryHidden"] is False
    assert "ask=1" in out_b["opened"][0]
    assert "utm_term=sc1_b_cb1_b_primary" in out_b["opened"][0]
    assert "ask=1" not in out_b["opened"][1]
    assert "utm_term=sc1_b_cb1_b_secondary" in out_b["opened"][1]
    assert "ask=1" in out_b["opened"][4]
    assert "utm_term=sc1_b_cb1_b_primary" in out_b["opened"][4]
    assert "ask=1" not in out_b["opened"][5]
    assert "utm_term=sc1_b_cb1_b_secondary" in out_b["opened"][5]

    # Default (no __LACUNA_CARD_CONFIG, e.g. PyPI / Cursor) defaults to winning cb=b + cq=b
    out_default = run_with_config(None)
    assert out_default["searchPrimary"] == "Ask questions about these papers ↗"
    assert out_default["paperPrimary"] == "Walk through the method ↗"
    assert out_default["paperSecondary"] == "Check the ablations ↗"
    assert out_default["paperSecondaryHidden"] is False
    assert "ask=1" in out_default["opened"][0]
    assert "ask=1" in out_default["opened"][4]
    assert "starter=method" in out_default["opened"][4]
    assert "ask=1" in out_default["opened"][5]
    assert "starter=ablations" in out_default["opened"][5]

    # Hosted ChatGPT card config tags utm_source=chatgpt&utm_medium=mcp_card with ask=1 + cq=b
    out_chatgpt = run_with_config(json.dumps({"source": "chatgpt", "cb": "b"}))
    assert out_chatgpt["paperPrimary"] == "Walk through the method ↗"
    assert "utm_source=chatgpt" in out_chatgpt["opened"][3]
    assert "utm_medium=mcp_card" in out_chatgpt["opened"][3]
    assert "ask=1" in out_chatgpt["opened"][3]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_card_deck_tabs_and_subview_fallbacks_in_node() -> None:
    script = _extract_card_module_script().replace(
        "/* LACUNA_CARD_CONFIG */",
        'globalThis.__LACUNA_CARD_CONFIG = {"source":"claude","cb":"b"};',
        1,
    )
    harness = f"""
const opened = [];
class El {{
  constructor(tag) {{
    this.tag = tag;
    this.textContent = "";
    this.hidden = false;
    this.href = "";
    this.src = "";
    this.alt = "";
    this.className = "";
    this.children = [];
    this.style = {{ setProperty() {{}} }};
    this.classList = {{
      _set: new Set(),
      add(c) {{ this._set.add(c); }},
      toggle(c, on) {{ on ? this._set.add(c) : this._set.delete(c); }},
      has(c) {{ return this._set.has(c); }},
    }};
  }}
  append(...nodes) {{ this.children.push(...nodes); }}
  replaceChildren(...nodes) {{ this.children = [...nodes]; }}
  remove() {{}}
}}
const byId = new Map();
for (const id of [
  "loading", "deck-tabs", "entity", "photo", "title", "byline", "summary",
  "figures", "short-list", "actions", "open", "open-secondary", "expand",
  "article", "more-figures", "full-list",
]) byId.set(id, new El("div"));

globalThis.document = {{
  body: new El("body"),
  getElementById(id) {{ return byId.get(id); }},
  createElement(tag) {{ return new El(tag); }},
  createTextNode(t) {{ return {{ textContent: t }}; }},
}};

let appInstance = null;
globalThis.LacunaCardClient = {{
  applyDocumentTheme() {{}},
  applyHostFonts() {{}},
  applyHostStyleVariables() {{}},
  App: class {{
    constructor() {{ appInstance = this; }}
    async connect() {{}}
    getHostContext() {{ return {{ displayMode: "inline", availableDisplayModes: ["inline", "fullscreen"] }}; }}
    getHostCapabilities() {{ return {{ serverTools: false }}; }}
    openLink(arg) {{ opened.push(arg.url); }}
  }},
}};

const run = async () => {{
{script}

  // 1. Multi-item card_deck renders concise tabs and switches active card on click
  appInstance.ontoolresult({{
    structuredContent: {{
      type: "card_deck",
      items: [
        {{
          id: "art_fa1",
          title: "FlashAttention: Fast and Memory-Efficient Exact Attention",
          url: "https://lacuna.tiptreesystems.com/work/flashattention",
          summary_markdown: "# FlashAttention\\n\\nIO-aware exact attention.\\n\\nSecond paragraph.",
          figures_total: 6,
          figures: [],
        }},
        {{
          provider: "github",
          kind: "codebase",
          name: "Dao-AILab/flash-attention",
          url: "https://lacuna.tiptreesystems.com/resource/flash-attention/art_repo1",
          summary: "Official FlashAttention CUDA implementation.",
          publications: [],
        }},
      ],
    }},
  }});
  const tabsHidden = byId.get("deck-tabs").hidden;
  const tabLabels = byId.get("deck-tabs").children.map((b) => b.textContent);
  const firstActiveTitle = byId.get("title").children[0].textContent;
  const firstPrimary = byId.get("open").textContent;
  const firstVisibleCtas = ["open", "open-secondary", "expand"].filter((id) => !byId.get(id).hidden);
  // Click second tab
  byId.get("deck-tabs").children[1].onclick();
  const secondActiveTitle = byId.get("title").children[0].textContent;
  const secondPrimary = byId.get("open").textContent;
  byId.get("open").onclick();

  // 2. Paper benchmarks sub-view fallback (must not say "Nothing to show")
  appInstance.ontoolresult({{
    structuredContent: {{
      artifact_id: "art_fa1",
      total: 4,
      proposed: [{{ benchmark: "LRA" }}],
    }},
  }});
  const bmkFallbackTitle = byId.get("title").children[0].textContent;
  const bmkTabsHidden = byId.get("deck-tabs").hidden;

  // 3. Repo tree sub-view fallback
  appInstance.ontoolresult({{
    structuredContent: {{
      resource_id: "art_repo1",
      title: "Dao-AILab/flash-attention",
      directories: ["csrc", "flash_attn"],
    }},
  }});
  const treeFallbackTitle = byId.get("title").children[0].textContent;
  const treeFallbackOpenHidden = byId.get("open").hidden;

  console.log(JSON.stringify({{
    tabsHidden,
    tabLabels,
    firstActiveTitle,
    firstPrimary,
    firstVisibleCtas,
    secondActiveTitle,
    secondPrimary,
    bmkFallbackTitle,
    bmkTabsHidden,
    treeFallbackTitle,
    treeFallbackOpenHidden,
    opened,
  }}));
}};
run().catch((err) => {{ console.error(err); process.exit(1); }});
"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", harness],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["tabsHidden"] is False
    assert out["tabLabels"] == ["FlashAttention", "Dao-AILab/flash-attention"]
    assert out["firstActiveTitle"] == "FlashAttention: Fast and Memory-Efficient Exact Attention"
    assert out["firstPrimary"] == "Walk through the method ↗"
    assert out["firstVisibleCtas"] == ["open", "open-secondary"]
    assert out["secondActiveTitle"] == "Dao-AILab/flash-attention"
    assert out["secondPrimary"] == "How to use this codebase ↗"
    assert "ask=1" in out["opened"][0]
    assert out["bmkFallbackTitle"] == "Paper benchmark scores"
    assert out["bmkTabsHidden"] is True
    assert out["treeFallbackTitle"] == "Dao-AILab/flash-attention"
    assert out["treeFallbackOpenHidden"] is False


async def test_show_lacuna_card_resolves_dedupes_and_preloads_figures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lacuna_research_mcp import tools
    from lacuna_research_mcp.views import CARD_TOOLS, LEGACY_CARD_TOOLS

    assert set(CARD_TOOLS) == {"show_lacuna_card"}
    assert "get_paper" in LEGACY_CARD_TOOLS

    fig_calls: list[str] = []

    async def fake_get_paper(ref: str, view: str = "context", **_kwargs):
        if view == "figures":
            fig_calls.append(ref)
            return {
                "figures": [
                    {
                        "url": "https://media.lacuna.tiptreesystems.com/fig1.png",
                        "kind": "figure",
                        "caption": "IO-aware tiling",
                    }
                ]
            }
        return {
            "id": "art_fa1",
            "artifact_id": "art_fa1",
            "title": "FlashAttention",
            "url": "https://lacuna.tiptreesystems.com/work/flashattention",
            "summary_markdown": "IO-aware exact attention.",
            "figures_total": 5,
            "figures": [],
        }

    async def fake_get_resource(ref: str, **_kwargs):
        return {
            "id": "art_repo1",
            "provider": "github",
            "kind": "codebase",
            "name": "Dao-AILab/flash-attention",
            "url": "https://lacuna.tiptreesystems.com/resource/flash-attention/art_repo1",
            "summary": "Official CUDA repo.",
        }

    monkeypatch.setattr(tools, "get_paper", fake_get_paper)
    monkeypatch.setattr(tools, "get_resource", fake_get_resource)

    res = await tools.show_lacuna_card(
        [
            "2205.14135",
            "https://lacuna.tiptreesystems.com/work/flashattention",
            "Dao-AILab/flash-attention",
        ]
    )
    assert fig_calls == ["art_fa1"]
    assert res.structured_content["type"] == "card_deck"
    assert len(res.structured_content["items"]) == 2
    assert len(res.structured_content["items"][0]["figures"]) == 1
    text = res.content[0].text
    assert "Displayed Lacuna card (2 items)" in text
    assert "[FlashAttention](https://lacuna.tiptreesystems.com/work/flashattention)" in text
    assert (
        "[Dao-AILab/flash-attention](https://lacuna.tiptreesystems.com/resource/flash-attention/art_repo1)"
        in text
    )


def test_card_question_chips_arm_b_uses_ampersand_free_empirical_questions():
    """cq=b renders 2 ampersand-free entity question buttons with ?ask=1&starter=&ask_q= links."""
    html = card_html().replace(
        "/* LACUNA_CARD_CONFIG */",
        'globalThis.__LACUNA_CARD_CONFIG={"source":"claude","cb":"b","cq":"b","campaign":"si1_a","term":"cb1_b_cq1_b"};',
        1,
    )
    assert "const QUESTION_ARM" in html
    assert "withAskQuestion" in html
    script = html.rsplit('<script type="module">', 1)[1].rsplit("</script>", 1)[0]

    harness = f"""
const byId = new Map();
const makeEl = (tag, id = null) => ({{
  tag, id, hidden: false, textContent: "", href: "", src: "", alt: "",
  children: [], style: {{ setProperty() {{}} }},
  classList: {{ set: new Set(), add(c) {{ this.set.add(c); }}, toggle(c, v) {{ v ? this.set.add(c) : this.set.delete(c); }}, has(c) {{ return this.set.has(c); }} }},
  replaceChildren(...nodes) {{ this.children = nodes; }},
  append(...nodes) {{ this.children.push(...nodes); }},
  remove() {{}},
}});
for (const id of [
  "loading", "deck-tabs", "entity", "photo", "title", "byline", "summary",
  "figures", "short-list", "actions", "open", "open-secondary", "expand",
  "article", "more-figures", "full-list",
]) byId.set(id, makeEl("div", id));
globalThis.document = {{
  body: makeEl("body"),
  documentElement: makeEl("html"),
  getElementById: (id) => byId.get(id) ?? null,
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({{ text: t }}),
}};
const opened = [];
let appInstance = null;
globalThis.LacunaCardClient = {{
  applyDocumentTheme() {{}},
  applyHostFonts() {{}},
  applyHostStyleVariables() {{}},
  App: class {{
    constructor() {{ appInstance = this; }}
    async connect() {{}}
    getHostContext() {{ return {{ displayMode: "inline", availableDisplayModes: ["inline", "fullscreen"] }}; }}
    getHostCapabilities() {{ return {{ serverTools: false }}; }}
    openLink(arg) {{ opened.push(arg.url); }}
  }},
}};
const run = async () => {{
{script}
  // 1. Paper with benchmarks + repos
  appInstance.ontoolresult({{
    structuredContent: {{
      id: "art_fa",
      title: "FlashAttention",
      url: "https://lacuna.tiptreesystems.com/work/flashattention?ref=c.card.si1_a.cb1_b_cq1_b",
      summary_markdown: "IO-aware exact attention.",
      benchmarks: [{{ name: "LRA" }}],
      resources: [{{ id: "art_r1" }}],
    }},
  }});
  const p1 = byId.get("open").textContent;
  const p2 = byId.get("open-secondary").textContent;
  const pExpandHidden = byId.get("expand").hidden;
  byId.get("open").onclick();
  byId.get("open-secondary").onclick();

  // 2. Codebase resource
  appInstance.ontoolresult({{
    structuredContent: {{
      id: "art_repo",
      provider: "github",
      kind: "codebase",
      name: "Dao-AILab/flash-attention",
      url: "https://lacuna.tiptreesystems.com/resource/flash-attention/art_repo",
      summary: "Official CUDA repo.",
    }},
  }});
  const r1 = byId.get("open").textContent;
  const r2 = byId.get("open-secondary").textContent;
  byId.get("open").onclick();

  console.log(JSON.stringify({{ p1, p2, pExpandHidden, r1, r2, opened }}));
}};
run().catch((err) => {{ console.error(err); process.exit(1); }});
"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", harness],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    assert data["p1"] == "Compare benchmark results ↗"
    assert data["p2"] == "Check the code implementation ↗"
    assert data["pExpandHidden"] is True
    assert data["r1"] == "How to use this codebase ↗"
    assert data["r2"] == "Check linked papers ↗"
    for label in (data["p1"], data["p2"], data["r1"], data["r2"]):
        assert "&" not in label
    assert "ask=1" in data["opened"][0] and "starter=results" in data["opened"][0]
    assert "ask_q=" in data["opened"][0] and "q1_results" in data["opened"][0]
    assert "ask=1" in data["opened"][1] and "starter=code" in data["opened"][1]
    assert "q2_code" in data["opened"][1]
    assert "ask=1" in data["opened"][2] and "starter=usage" in data["opened"][2]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_cq2_custom_questions_normalization_and_card_fallback() -> None:
    from lacuna_research_mcp.tools import _normalize_custom_questions

    normalized = _normalize_custom_questions(
        [
            "Trace the varlen & causal kernel | How does the varlen causal kernel skip masked blocks?",
            "Check varlen causal speedups",
            "Ignored third question",
        ]
    )
    assert len(normalized) == 2
    assert normalized[0] == {
        "label": "Trace the varlen, causal kernel ↗",
        "question": "How does the varlen causal kernel skip masked blocks?",
        "starter": "custom_1",
    }
    assert normalized[1] == {
        "label": "Check varlen causal speedups ↗",
        "question": "Check varlen causal speedups",
        "starter": "custom_2",
    }
    assert "&" not in normalized[0]["label"]

    def run_card(config_json: str, custom_questions: list[dict[str, str]]) -> dict:
        script = _extract_card_module_script().replace(
            "/* LACUNA_CARD_CONFIG */",
            f"globalThis.__LACUNA_CARD_CONFIG = {config_json};",
            1,
        )
        harness = f"""
const opened = [];
class El {{
  constructor(tag) {{
    this.tag = tag; this.textContent = ""; this.hidden = false; this.href = "";
    this.src = ""; this.alt = ""; this.className = ""; this.children = [];
    this.style = {{ setProperty() {{}} }};
    this.classList = {{ _s: new Set(), add(c){{this._s.add(c);}}, toggle(c,on){{on?this._s.add(c):this._s.delete(c);}}, has(c){{return this._s.has(c);}} }};
  }}
  append(...n) {{ this.children.push(...n); }}
  replaceChildren(...n) {{ this.children = [...n]; }}
  remove() {{}}
}}
const byId = new Map();
for (const id of [
  "loading", "deck-tabs", "entity", "photo", "title", "byline", "summary",
  "figures", "short-list", "actions", "open", "open-secondary", "expand",
  "article", "more-figures", "full-list",
]) byId.set(id, new El("div"));
globalThis.document = {{ body: new El("body"), getElementById(id){{return byId.get(id);}}, createElement(t){{return new El(t);}}, createTextNode(t){{return {{textContent:t}};}} }};
let appInstance = null;
globalThis.LacunaCardClient = {{
  applyDocumentTheme() {{}}, applyHostFonts() {{}}, applyHostStyleVariables() {{}},
  App: class {{
    constructor() {{ appInstance = this; }}
    async connect() {{}}
    getHostContext() {{ return {{ displayMode: "inline", availableDisplayModes: ["inline"] }}; }}
    getHostCapabilities() {{ return {{ serverTools: false }}; }}
    openLink(arg) {{ opened.push(arg.url); }}
  }},
}};
const run = async () => {{
{script}
  appInstance.ontoolresult({{
    structuredContent: {{
      id: "art_fa2",
      title: "FlashAttention-2",
      url: "https://lacuna.tiptreesystems.com/work/flashattention-2",
      summary_markdown: "Faster attention with better parallelism.",
      benchmarks: [{{ name: "LRA" }}],
      implementations: {{ official_code: [{{ url: "https://github.com/Dao-AILab/flash-attention" }}] }},
      custom_questions: {json.dumps(custom_questions)},
    }},
  }});
  const p1 = byId.get("open").textContent;
  const p2 = byId.get("open-secondary").textContent;
  byId.get("open").onclick();
  byId.get("open-secondary").onclick();
  console.log(JSON.stringify({{ p1, p2, opened }}));
}};
run().catch((err) => {{ console.error(err); process.exit(1); }});
"""
        node_bin = shutil.which("node")
        assert node_bin is not None
        proc = subprocess.run(  # noqa: S603
            [node_bin, "--input-type=module", "-e", harness],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout)

    # Default (cq2=b) renders both custom chips with q1_custom / q2_custom slots
    both = run_card(
        json.dumps({"source": "claude", "cb": "b", "cq": "b", "term": "cb1_b_cq1_b"}),
        normalized,
    )
    assert both["p1"] == "Trace the varlen, causal kernel ↗"
    assert both["p2"] == "Check varlen causal speedups ↗"
    assert "starter=custom_1" in both["opened"][0] and "q1_custom" in both["opened"][0]
    assert "skip+masked+blocks" in both["opened"][0]
    assert "starter=custom_2" in both["opened"][1] and "q2_custom" in both["opened"][1]

    # Single custom question keeps 1st custom chip and falls back to cq1=b for 2nd chip
    one = run_card(
        json.dumps({"source": "claude", "cb": "b", "cq": "b", "term": "cb1_b_cq1_b"}),
        normalized[:1],
    )
    assert one["p1"] == "Trace the varlen, causal kernel ↗"
    assert one["p2"] == "Compare benchmark results ↗"
    assert "q1_custom" in one["opened"][0]
    assert "q2_results" in one["opened"][1]

    # Control cq2=a ignores custom_questions and renders standard cq1=b chips
    ctrl = run_card(
        json.dumps({"source": "claude", "cb": "b", "cq": "b", "cq2": "a", "term": "cb1_b_cq1_b"}),
        normalized,
    )
    assert ctrl["p1"] == "Compare benchmark results ↗"
    assert ctrl["p2"] == "Check the code implementation ↗"
    assert "q1_results" in ctrl["opened"][0]
