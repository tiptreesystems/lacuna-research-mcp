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
    assert 'u.searchParams.set("utm_source", "mcp_card")' in html
    assert 'u.searchParams.set("utm_medium", "mcp_card")' in html
    assert 'image.classList.add("clickable")' in html
    assert '$("title").replaceChildren(linkNode(card.title, card.url))' in html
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
  "figures", "short-list", "actions", "open", "expand",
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
