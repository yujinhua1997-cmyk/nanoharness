"""Unit tests for SQLiteMemoryStore, ModelRouter, and SkillRegistry."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from nanoharness import ModelRouter, SkillRegistry, SQLiteMemoryStore


class TestMemoryRouterSkills(unittest.TestCase):
    """Verify 3-layer memory, RRF hybrid search, conflict resolution, routing, and skills."""

    def test_three_layer_memory_rrf_synonym_decay_and_conflict_resolution(self) -> None:
        """Verify FTS5+CJK RRF retrieval, synonym expansion, recency decay, and polarity superseding."""
        mem = SQLiteMemoryStore(
            ":memory:",
            synonyms={"crypto": ["加密货币", "币圈"], "firewall": ["防火墙", "waf"]},
            decay_half_life_days=10.0,
        )
        now = int(time.time())
        # Old preference: prefer crypto -> later superseded by avoid crypto!
        mem.upsert_memory(
            mem_key="sector_pref_1",
            mem_value="偏好 Crypto 市场",
            layer="semantic",
            created_at=now - 86400 * 5,
        )
        mem.upsert_memory(
            mem_key="sector_pref_2",
            mem_value="避开 Crypto 市场",
            layer="semantic",
            created_at=now,
        )
        active_sem = mem.list_memories(layer="semantic", include_superseded=False)
        self.assertEqual(len(active_sem), 1)
        self.assertIn("避开", active_sem[0]["mem_value"])

        # Add episodic lesson & procedural SOP and test CJK synonym RRF recall
        mem.upsert_memory(
            mem_key="old_firewall_incident",
            mem_value="Old WAF bypass lesson from 60 days ago",
            layer="episodic",
            created_at=now - 86400 * 60,
        )
        mem.upsert_memory(
            mem_key="recent_firewall_rule",
            mem_value="Recent firewall containment SOP for critical CVE",
            layer="procedural",
            created_at=now,
        )
        hits = mem.search_memories("防火墙 规则", limit=5, now_ts=now)
        self.assertGreaterEqual(len(hits), 2)
        # Recent matching memory ranks ahead of 60-day-old memory due to exponential decay
        self.assertEqual(hits[0]["mem_key"], "recent_firewall_rule")

    def test_model_router_lookup_guard_and_fallback(self) -> None:
        """Verify simple-lookup guard prevents unnecessary reasoning calls and fallback works."""
        router = ModelRouter(fast_model="deepseek-chat", reasoner_model="deepseek-reasoner")
        # Short status lookup stays on fast model
        d_fast = router.route("查询当前告警状态")
        self.assertEqual(d_fast.model, "deepseek-chat")
        # Complex root-cause analysis upgrades to reasoner
        d_deep = router.route("请帮我深度分析为什么这批告警出现了根因偏移，并对比两条处置方案的权衡")
        self.assertEqual(d_deep.model, "deepseek-reasoner")
        # Fallback downgrades reasoner -> fast
        self.assertEqual(router.fallback_on_error("deepseek-reasoner"), "deepseek-chat")
        self.assertIsNone(router.fallback_on_error("deepseek-chat"))

    def test_skill_registry_progressive_disclosure(self) -> None:
        """Verify directory scanning of SKILL.md frontmatter, lightweight catalog, and on-demand loading."""
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "ransomware_sop"
            sdir.mkdir()
            (sdir / "SKILL.md").write_text(
                "---\nname: ransomware_sop\ndescription: Containment SOP for ransomware hosts\n---\n\n"
                "# Steps\n1. Isolate host.\n2. Preserve memory dump.\n",
                encoding="utf-8",
            )
            reg = SkillRegistry(tmp)
            catalog = reg.render_catalog()
            self.assertIn("ransomware_sop", catalog)
            self.assertNotIn("Preserve memory dump", catalog)  # Not leaked into static prompt!

            loaded = reg.load_skill("ransomware_sop")
            self.assertIn("Preserve memory dump", loaded["instructions"])


if __name__ == "__main__":
    unittest.main()
