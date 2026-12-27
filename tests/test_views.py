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
    assert '/* LACUNA_CARD_CONFIG */' in html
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
  "loading", "entity", "photo", "title", "byline", "summary",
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
  byId.get("open").onclick();

  console.log(JSON.stringify({{
    serverCalls,
    upgradedOpenText,
    bmkOpenText,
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
    assert out["upgradedOpenText"] == "Explore 13 figures & 2 repos on Lacuna ↗"
    assert out["bmkOpenText"] == "Compare 2,990 scores on Lacuna ↗"
    assert out["figClickable"] is True
    assert out["opened"] == [
        "https://lacuna.tiptreesystems.com/work/flashattention?utm_source=mcp_card&utm_medium=mcp_card",
        "https://lacuna.tiptreesystems.com/work/flashattention?utm_source=mcp_card&utm_medium=mcp_card",
        "https://lacuna.tiptreesystems.com/work/flashattention?utm_source=mcp_card&utm_medium=mcp_card",
        "https://lacuna.tiptreesystems.com/benchmark/gsm8k?utm_source=claude&utm_medium=mcp_card",
    ]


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
  "loading", "entity", "photo", "title", "byline", "summary",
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

    # Arm A (browse-first)
    out_a = run_with_config(
        json.dumps({"source": "claude", "cb": "a", "campaign": "si1_c", "term": "sc1_b_cb1_a"})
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

    # Arm B (ask-first)
    out_b = run_with_config(
        json.dumps({"source": "claude", "cb": "b", "campaign": "si1_c", "term": "sc1_b_cb1_b"})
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
