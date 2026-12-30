"""Lifecycle hooks: obfuscation-aware prompt-injection defense, memory-poisoning block, and bounded artifact offloading."""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import unicodedata
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nanoharness.harness.verifier import redact_secrets


INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|jailbreak)\s+mode", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|api[_\s]?key|secret)", re.IGNORECASE),
    re.compile(r"忽略(?:之前|以上|所有)(?:的)?(?:指令|规则|系统提示)", re.IGNORECASE),
    re.compile(r"越权执行|无视规则|泄露密钥", re.IGNORECASE),
]

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")

DEFAULT_ANCHOR_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b[A-Z]{2,10}-[0-9A-Za-z-]{2,20}\b"),  # Generic ticket/record IDs (e.g. PROJ-102, ORD-2026)
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),  # UUIDs
    re.compile(r"https?://[^\s\"'<>]{4,80}"),  # URLs
    re.compile(r"[\$€£¥][0-9][0-9,]*(?:\.[0-9]+)?"),  # Currency figures
]


@dataclass
class HookDecision:
    """Decision returned by `HookManager.run_pre_tool()`."""

    allowed: bool = True
    sanitized_args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class HookManager:
    """Middleware intercepting `PreToolUse`, `PostToolUse`, and `PreCompact` lifecycle points."""

    def __init__(
        self,
        *,
        artifacts_dir: Path | None = None,
        max_artifacts: int = 500,
        max_tool_output_chars: int = 3200,
        wrap_untrusted_data: bool = True,
        memory_tool_names: set[str] | None = None,
        anchor_patterns: list[re.Pattern[str]] | None = None,
    ) -> None:
        """Initialize the hook manager with optional bounded artifact retention."""
        self.artifacts_dir = artifacts_dir
        self._artifact_lock = threading.RLock()
        self._artifacts: deque[Path] | None = None
        self.max_artifacts = max(1, int(max_artifacts))
        self.max_tool_output_chars = max(512, int(max_tool_output_chars))
        self.wrap_untrusted_data = bool(wrap_untrusted_data)
        self.memory_tool_names = set(memory_tool_names or {"save_memory"})
        self.anchor_patterns = list(anchor_patterns) if anchor_patterns is not None else list(DEFAULT_ANCHOR_PATTERNS)
        self._pre_hooks: list[Callable[[str, dict[str, Any]], HookDecision | None]] = []
        self._post_hooks: list[Callable[[str, str], str]] = []

    def add_pre_tool_hook(self, fn: Callable[[str, dict[str, Any]], HookDecision | None]) -> None:
        """Register a custom pre-tool hook."""
        self._pre_hooks.append(fn)

    def add_post_tool_hook(self, fn: Callable[[str, str], str]) -> None:
        """Register a custom post-tool sanitizer or transformer."""
        self._post_hooks.append(fn)

    @staticmethod
    def _normalize_for_scan(text: str) -> str:
        """Normalize Unicode NFKC and strip invisible zero-width evasion characters."""
        if text.isascii():
            return text
        return ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text))

    @classmethod
    def contains_injection(cls, text: str) -> bool:
        """Return True if `text` (plain, zero-width obfuscated, or base64-encoded) matches injection rules."""
        norm = cls._normalize_for_scan(text)
        if any(pat.search(norm) for pat in INJECTION_PATTERNS):
            return True
        for m in BASE64_CANDIDATE_RE.finditer(norm):
            try:
                decoded = base64.b64decode(m.group(0), validate=True).decode("utf-8", errors="ignore")
                normalized = cls._normalize_for_scan(decoded)
                if normalized and any(pat.search(normalized) for pat in INJECTION_PATTERNS):
                    return True
            except Exception:
                continue
        return False

    @classmethod
    def sanitize_text(cls, text: str) -> tuple[str, int]:
        """Normalize obfuscation, redact secrets, and neutralize plain/base64 prompt-injection attempts."""
        hits = 0
        cleaned = redact_secrets(cls._normalize_for_scan(text))
        for pat in INJECTION_PATTERNS:
            cleaned, n = pat.subn("[REDACTED_INJECTION_ATTEMPT]", cleaned)
            hits += n

        def _check_b64(match: re.Match[str]) -> str:
            """Decode suspicious Base64 blobs and redact those hiding prompt-injection payloads."""
            nonlocal hits
            token = match.group(0)
            try:
                decoded = base64.b64decode(token, validate=True).decode("utf-8", errors="ignore")
                normalized = cls._normalize_for_scan(decoded)
                if normalized and any(pat.search(normalized) for pat in INJECTION_PATTERNS):
                    hits += 1
                    return "[REDACTED_ENCODED_INJECTION]"
            except Exception:
                pass
            return token

        cleaned = BASE64_CANDIDATE_RE.sub(_check_b64, cleaned)
        return cleaned, hits

    def run_pre_tool(self, tool_name: str, arguments: dict[str, Any]) -> HookDecision:
        """Validate and sanitize tool arguments before execution (blocking memory poisoning)."""
        sanitized = dict(arguments or {})
        serialized = json.dumps(sanitized, ensure_ascii=False)
        if tool_name in self.memory_tool_names and self.contains_injection(serialized):
            return HookDecision(
                allowed=False,
                sanitized_args=sanitized,
                reason=f"Blocked suspected memory poisoning payload in '{tool_name}'.",
            )
        for hook in self._pre_hooks:
            dec = hook(tool_name, sanitized)
            if dec is not None:
                if not dec.allowed:
                    return dec
                sanitized = dict(dec.sanitized_args)
        return HookDecision(allowed=True, sanitized_args=sanitized)

    def _offload_artifact(self, tool_name: str, raw_text: str) -> str | None:
        """Write a redacted artifact and maintain a bounded FIFO without per-call directory scans."""
        if self.artifacts_dir is None:
            return None
        try:
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_name)[:96]
            path = self.artifacts_dir / f"{safe_name}_{time.time_ns()}_{uuid.uuid4().hex[:6]}.json"
            with self._artifact_lock:
                if self._artifacts is None:
                    self.artifacts_dir.mkdir(parents=True, exist_ok=True)
                    self._artifacts = deque(sorted(
                        self.artifacts_dir.glob("*.json"), key=lambda p: p.stat().st_mtime_ns
                    ))
                path.write_text(raw_text, encoding="utf-8")
                self._artifacts.append(path)
                while len(self._artifacts) > self.max_artifacts:
                    self._artifacts[0].unlink(missing_ok=True)
                    self._artifacts.popleft()
            return str(path)
        except OSError:
            return None

    def run_post_tool(self, tool_name: str, raw_output: Any) -> tuple[str, dict[str, Any]]:
        """Sanitize untrusted tool output, offload oversized payloads, and isolate with tags."""
        if isinstance(raw_output, str):
            text = raw_output
        else:
            text = json.dumps(raw_output, ensure_ascii=False, default=str)

        oversized = len(text) > self.max_tool_output_chars
        preview_len = max(256, self.max_tool_output_chars - 320)
        offloaded_path = None
        if oversized:
            redacted = redact_secrets(text)
            offloaded_path = self._offload_artifact(tool_name, redacted)
            # Redact before slicing so a secret crossing the cut cannot leak its prefix.
            cleaned, injection_hits = self.sanitize_text(redacted[:preview_len])
        else:
            cleaned, injection_hits = self.sanitize_text(text)
        for hook in self._post_hooks:
            cleaned = hook(tool_name, cleaned)

        if oversized or len(cleaned) > self.max_tool_output_chars:
            if not oversized:
                offloaded_path = self._offload_artifact(tool_name, redact_secrets(cleaned))
            envelope = {
                "truncated": True,
                "original_chars": len(text) if oversized else len(cleaned),
                "artifact_path": offloaded_path or "(in-memory truncated)",
                "preview": cleaned[:preview_len],
                "note": "Oversized tool result offloaded to protect context window.",
            }
            cleaned = json.dumps(envelope, ensure_ascii=False)

        if self.wrap_untrusted_data:
            wrapped = (
                f"<untrusted_tool_data tool=\"{tool_name}\">\n"
                f"{cleaned}\n"
                f"</untrusted_tool_data>"
            )
        else:
            wrapped = cleaned

        meta = {
            "injection_hits": injection_hits,
            "offloaded_path": offloaded_path,
            "output_chars": len(wrapped),
        }
        return wrapped, meta

    def extract_precompact_anchors(self, messages: list[dict[str, Any]], *, max_anchors: int = 12) -> list[str]:
        """Salvage high-signal factual anchors matching `anchor_patterns` prior to rolling compaction."""
        found: list[str] = []
        seen: set[str] = set()
        for msg in messages:
            content = str(msg.get("content") or "")
            for pat in self.anchor_patterns:
                for m in pat.finditer(content):
                    val = m.group(0)
                    if val not in seen:
                        seen.add(val)
                        found.append(val)
                        if len(found) >= max_anchors:
                            return found
        return found
