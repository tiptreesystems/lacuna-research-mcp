"""Validate Agent Skills under skills/*/SKILL.md."""

from __future__ import annotations

import re
from pathlib import Path

from lacuna_research_mcp.tools import TOOL_FUNCTIONS

SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"
VALID_TOOL_NAMES = {func.__name__ for func in TOOL_FUNCTIONS}
BANNED_WORDS = (
    "delve",
    "leverage",
    "harness",
    "utilize",
    "landscape",
    "realm",
    "robust",
    "seamless",
    "game-changer",
    "game-changing",
    "cutting-edge",
    "supercharge",
    "unlock",
    "future-proof",
    "transformative",
    "furthermore",
    "moreover",
    "straightforward",
)
TOOL_REF_RE = re.compile(r"`((?:search|get)_[a-z_]+)`")


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    _, fm_block, body = text.split("---\n", 2)
    fields: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            fields[key.strip()] = val.strip().strip('"').strip("'")
    return fields, body


def test_all_skills_have_valid_frontmatter_tools_and_voice() -> None:
    skill_files = sorted(SKILLS_DIR.glob("*/SKILL.md"))
    assert len(skill_files) >= 2

    for skill_path in skill_files:
        text = skill_path.read_text(encoding="utf-8")
        fields, _body = _parse_frontmatter(text)
        assert fields.get("name") == skill_path.parent.name
        description = fields.get("description", "")
        assert len(description) >= 20
        assert "\u2014" not in description, f"Em dash in {skill_path} description"

        lowered = text.lower()
        for banned in BANNED_WORDS:
            assert not re.search(rf"\b{re.escape(banned)}\b", lowered), (
                f"Banned word {banned!r} found in {skill_path}"
            )

        referenced = set(TOOL_REF_RE.findall(text))
        unknown = referenced - VALID_TOOL_NAMES
        assert not unknown, f"Unknown tool references in {skill_path}: {sorted(unknown)}"
