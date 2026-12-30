"""Progressive-disclosure Markdown Skill registry (lightweight catalog + on-demand SOP loading)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SkillRecord:
    """In-memory representation of a registered domain skill."""

    name: str
    description: str
    content: str
    source_path: str = ""


class SkillRegistry:
    """Manages domain SOP skills loaded from `SKILL.md` files or registered programmatically."""

    _FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)

    def __init__(self, skills_dir: Path | str | None = None) -> None:
        """Initialize the skill registry and optionally scan a directory of `SKILL.md` folders."""
        self._skills: dict[str, SkillRecord] = {}
        if skills_dir is not None:
            self.load_from_directory(Path(skills_dir))

    def register_skill(self, *, name: str, description: str, content: str, source_path: str = "") -> SkillRecord:
        """Programmatically register a skill."""
        rec = SkillRecord(
            name=name.strip(),
            description=description.strip(),
            content=content.strip(),
            source_path=source_path,
        )
        self._skills[rec.name] = rec
        return rec

    def load_from_directory(self, root: Path) -> int:
        """Scan `<root>/*/SKILL.md` files and register their metadata for progressive disclosure."""
        if not root.exists():
            return 0
        count = 0
        for skill_file in sorted(root.glob("*/SKILL.md")):
            raw = skill_file.read_text(encoding="utf-8")
            name = skill_file.parent.name
            description = f"Domain SOP for {name}"
            body = raw
            m = self._FRONTMATTER_RE.match(raw)
            if m:
                fm_text, body = m.group(1), m.group(2)
                for line in fm_text.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        k_clean = k.strip().lower()
                        v_clean = v.strip().strip('"').strip("'")
                        if k_clean == "name" and v_clean:
                            name = v_clean
                        elif k_clean == "description" and v_clean:
                            description = v_clean
            self.register_skill(
                name=name,
                description=description,
                content=body.strip(),
                source_path=str(skill_file),
            )
            count += 1
        return count

    def list_metadata(self) -> list[dict[str, str]]:
        """Return only lightweight `name` and `description` entries for the static system prompt."""
        return [{"name": s.name, "description": s.description} for s in self._skills.values()]

    def render_catalog(self) -> str:
        """Render a compact Markdown catalog for progressive disclosure in the system prompt."""
        if not self._skills:
            return ""
        lines = [
            "Available on-demand skills (call `load_skill` ONLY when relevant to the current task):"
        ]
        for s in self._skills.values():
            lines.append(f"- `{s.name}`: {s.description}")
        return "\n".join(lines)

    def load_skill(self, skill_name: str) -> dict[str, Any]:
        """Load the full SOP markdown instructions for a requested skill."""
        key = (skill_name or "").strip()
        rec = self._skills.get(key)
        if rec is None:
            return {
                "error": f"Skill '{key}' not found.",
                "available_skills": sorted(self._skills.keys()),
            }
        return {
            "name": rec.name,
            "description": rec.description,
            "instructions": rec.content,
        }
