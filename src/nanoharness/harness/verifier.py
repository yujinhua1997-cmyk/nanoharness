"""Pluggable zero-hallucination evidence grounding and secret-leak runtime verifier."""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("API_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("HEX_SECRET", re.compile(r"\b0x[a-fA-F0-9]{64}\b")),
    ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
]


_SECRET_PREFIXES = {"API_KEY": "sk-", "AWS_ACCESS_KEY": "AKIA", "HEX_SECRET": "0x", "JWT_TOKEN": "eyJ"}


def redact_secrets(text: str) -> str:
    """Replace any recognized secret/credential token in `text` with `[REDACTED_SECRET]`."""
    # Literal searches avoid evaluating four word-boundary regexes at every byte.
    for label, pattern in SECRET_PATTERNS:
        prefix = _SECRET_PREFIXES.get(label)
        if prefix is None:
            text = pattern.sub("[REDACTED_SECRET]", text)
            continue
        pos = text.find(prefix)
        if pos < 0:
            continue
        start = 0
        parts = []
        while pos >= 0:
            match = pattern.match(text, pos)
            if match:
                parts.extend((text[start:pos], "[REDACTED_SECRET]"))
                start = match.end()
                pos = start
            else:
                pos += 1
            pos = text.find(prefix, pos)
        if parts:
            parts.append(text[start:])
            text = "".join(parts)
    return text


@dataclass(frozen=True)
class VerificationIssue:
    """A single grounding violation or secret-leak finding detected in a model reply."""

    code: str
    severity: str
    message: str
    entity: str = ""


@dataclass
class VerificationResult:
    """Aggregate result produced by `RuntimeVerifier.verify()`."""

    passed: bool
    issues: list[VerificationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Serialize verification result for telemetry and flight recording."""
        return {
            "passed": self.passed,
            "issues": [
                {
                    "code": i.code,
                    "severity": i.severity,
                    "message": i.message,
                    "entity": i.entity,
                }
                for i in self.issues
            ],
        }


class EntityVerifierPlugin(Protocol):
    """Plugin interface for custom evidence grounding rules."""

    name: str
    run_without_tools: bool

    def check(self, reply_text: str, evidence_corpus: str) -> list[VerificationIssue]:
        """Return any verification issues found in `reply_text` given `evidence_corpus`."""
        ...


class SecretLeakGuard:
    """Detects accidental leakage of API keys, cloud keys, hex secrets, or JWT tokens."""

    name = "secret_leak_guard"
    run_without_tools = True

    def check(self, reply_text: str, evidence_corpus: str) -> list[VerificationIssue]:
        """Flag any secret-like credential pattern appearing in the assistant reply."""
        issues: list[VerificationIssue] = []
        for label, pat in SECRET_PATTERNS:
            for m in pat.finditer(reply_text):
                masked = m.group(0)[:6] + "***"
                issues.append(
                    VerificationIssue(
                        code="SECRET_LEAK",
                        severity="high",
                        message=f"Potential {label} leaked in reply ({masked}).",
                        entity=masked,
                    )
                )
        return issues


class NumericGroundingGuard:
    """Verifies currency figures and percentages against tool evidence (with decimal-ratio equivalence)."""

    name = "numeric_grounding_guard"
    run_without_tools = False
    _CURRENCY_RE = re.compile(r"[\$€£¥]([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)")
    _PCT_RE = re.compile(r"(?<![A-Za-z0-9_])(-?[0-9]+(?:\.[0-9]+)?)%")
    _NUM_RE = re.compile(r"(?:-[0-9]|[0-9])[0-9]*(?:\.[0-9]+)?")

    def __init__(self, *, min_currency_check: float = 1.0, tolerance: float = 0.02) -> None:
        """Configure minimum currency threshold and relative numeric tolerance."""
        self.min_currency_check = float(min_currency_check)
        self.tolerance = float(tolerance)

    def _extract_corpus_numbers(self, evidence_corpus: str) -> list[float]:
        """Extract unique numeric values once per corpus in ascending order."""
        cleaned = evidence_corpus.replace(",", "") if "," in evidence_corpus else evidence_corpus
        return sorted({float(value) for value in set(self._NUM_RE.findall(cleaned))})

    @staticmethod
    def _has_close_number(sorted_nums: list[float], target: float, tol: float) -> bool:
        """Find the first candidate inside the inclusive tolerance interval."""
        idx = bisect.bisect_left(sorted_nums, target - tol)
        return idx < len(sorted_nums) and sorted_nums[idx] <= target + tol

    def check(self, reply_text: str, evidence_corpus: str) -> list[VerificationIssue]:
        """Flag ungrounded currency figures and percentages when tool evidence is present."""
        if not any(mark in reply_text for mark in "$€£¥%") or not evidence_corpus.strip():
            return []
        corpus_nums = self._extract_corpus_numbers(evidence_corpus)
        issues: list[VerificationIssue] = []

        for m in self._CURRENCY_RE.finditer(reply_text):
            raw_val = m.group(1).replace(",", "")
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if val < self.min_currency_check:
                continue
            matched = self._has_close_number(corpus_nums, val, max(0.05, abs(val) * self.tolerance))
            if not matched:
                issues.append(
                    VerificationIssue(
                        code="UNGROUNDED_NUMBER",
                        severity="medium",
                        message=f"Figure '{m.group(0)}' not supported by tool evidence.",
                        entity=m.group(0),
                    )
                )

        for m in self._PCT_RE.finditer(reply_text):
            try:
                pct_val = float(m.group(1))
            except ValueError:
                continue
            ratio_val = pct_val / 100.0
            matched = self._has_close_number(
                corpus_nums, pct_val, max(0.15, abs(pct_val) * self.tolerance)
            ) or self._has_close_number(
                corpus_nums, ratio_val, max(0.002, abs(ratio_val) * self.tolerance)
            )
            if not matched:
                issues.append(
                    VerificationIssue(
                        code="UNGROUNDED_PERCENT",
                        severity="medium",
                        message=f"Percentage '{m.group(0)}' not supported by tool evidence.",
                        entity=m.group(0),
                    )
                )
        return issues


class PatternGroundingGuard:
    """Generic exact-token grounding plugin for any structured identifier pattern.

    Matches extracted full tokens from `reply_text` against the exact set of full tokens
    extracted from `evidence_corpus` (preventing substring false positives such as
    matching `10.0.0.1` inside `10.0.0.123`).

    Example:
        `PatternGroundingGuard(name="id_guard", pattern=r"\\bID-[0-9]{4,}\\b")`
    """

    run_without_tools = False

    def __init__(
        self,
        *,
        name: str,
        pattern: str | re.Pattern[str],
        code: str = "UNGROUNDED_ENTITY",
        severity: str = "high",
        case_insensitive: bool = True,
        ignore_values: set[str] | None = None,
    ) -> None:
        """Initialize a declarative exact-token pattern grounding guard."""
        self.name = name
        flags = re.IGNORECASE if case_insensitive else 0
        self._pattern = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
        self.code = code
        self.severity = severity
        self.case_insensitive = case_insensitive
        self.ignore_values = {
            v.lower() if case_insensitive else v for v in (ignore_values or ())
        }

    def check(self, reply_text: str, evidence_corpus: str) -> list[VerificationIssue]:
        """Verify every full regex match in `reply_text` exists as an exact token in `evidence_corpus`."""
        norm = str.lower if self.case_insensitive else (lambda s: s)
        pending: dict[str, str] = {}
        for match in self._pattern.finditer(reply_text):
            raw = match.group(0)
            key = norm(raw)
            if key not in self.ignore_values:
                pending.setdefault(key, raw)
        if not pending or not evidence_corpus.strip():
            return []
        evidence_tokens = {norm(m.group(0)) for m in self._pattern.finditer(evidence_corpus)}
        issues: list[VerificationIssue] = []
        for key, raw in pending.items():
            if key not in evidence_tokens:
                issues.append(
                    VerificationIssue(
                        code=self.code,
                        severity=self.severity,
                        message=f"Identifier '{raw}' does not appear in tool evidence.",
                        entity=raw,
                    )
                )
        return issues


class LLMJudgeVerifier:
    """Second-tier semantic grounding plugin catching entity swaps and logical contradictions."""

    name = "llm_judge_verifier"
    run_without_tools = False

    def __init__(
        self,
        llm: Any,
        *,
        model: str | None = None,
        max_corpus_chars: int = 4000,
    ) -> None:
        """Initialize the semantic LLM judge plugin."""
        self.llm = llm
        self.model = model
        self.max_corpus_chars = max(500, int(max_corpus_chars))

    def check(self, reply_text: str, evidence_corpus: str) -> list[VerificationIssue]:
        """Ask the judge LLM whether any claim contradicts, swaps, or inverts tool evidence."""
        if not evidence_corpus.strip() or not reply_text.strip():
            return []
        prompt = (
            "You are a strict factual consistency auditor. Compare the ASSISTANT REPLY against "
            "the TOOL EVIDENCE. Detect ONLY clear contradictions, entity swaps, or boolean "
            "inversions relative to the evidence.\n"
            'Return strict JSON: {"grounded": true|false, "issues": ["short issue description"]}.\n\n'
            f"TOOL EVIDENCE:\n{evidence_corpus[: self.max_corpus_chars]}\n\n"
            f"ASSISTANT REPLY:\n{reply_text[:2000]}"
        )
        try:
            resp = self.llm.chat(
                messages=[
                    {"role": "system", "content": "Output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw = (resp.content or "").strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("grounded") is False:
                raw_issues = data.get("issues") or ["Semantic contradiction with tool evidence."]
                return [
                    VerificationIssue(
                        code="SEMANTIC_CONTRADICTION",
                        severity="high",
                        message=str(item),
                        entity="semantic_claim",
                    )
                    for item in raw_issues[:5]
                ]
        except Exception:
            return []
        return []


class RuntimeVerifier:
    """Runs pluggable evidence-grounding and secret-leak guards on every assistant reply."""

    def __init__(
        self,
        plugins: list[EntityVerifierPlugin] | None = None,
        *,
        strict_no_tool_grounding: bool = False,
    ) -> None:
        """Initialize verifier with generic default plugins or custom user plugins."""
        self.plugins: list[EntityVerifierPlugin] = (
            list(plugins)
            if plugins is not None
            else [SecretLeakGuard(), NumericGroundingGuard()]
        )
        self.strict_no_tool_grounding = bool(strict_no_tool_grounding)

    def add_plugin(self, plugin: EntityVerifierPlugin) -> None:
        """Append an additional verifier plugin at runtime."""
        self.plugins.append(plugin)

    def verify(
        self,
        *,
        reply_text: str,
        tool_outputs: list[str],
        user_context: str = "",
        memory_context: str = "",
    ) -> VerificationResult:
        """Check `reply_text` against tool outputs, recalled context, and user input.

        On pure conversational turns (no tool outputs), plugins with `run_without_tools=True`
        (such as `SecretLeakGuard`) always execute, while evidence-grounding plugins only run
        when `tool_outputs` is non-empty or `strict_no_tool_grounding=True`.
        """
        has_tools = any(str(x).strip() for x in (tool_outputs or []))
        evidence_corpus = "\n".join(
            part for part in [*(tool_outputs or []), memory_context or "", user_context or ""] if str(part).strip()
        )
        issues: list[VerificationIssue] = []
        for plugin in self.plugins:
            always_run = bool(getattr(plugin, "run_without_tools", False))
            if not always_run and not has_tools and not self.strict_no_tool_grounding:
                continue
            issues.extend(plugin.check(reply_text, evidence_corpus))
        return VerificationResult(passed=len(issues) == 0, issues=issues)

    @staticmethod
    def build_correction_prompt(result: VerificationResult) -> str:
        """Build a concise self-correction instruction for the LLM after verification failure."""
        lines = ["Your previous draft failed runtime verification checks:"]
        for issue in result.issues[:8]:
            lines.append(f"- [{issue.code}] {issue.message}")
        lines.append(
            "Revise your response using ONLY facts, identifiers, and numbers explicitly present "
            "in the tool outputs or conversation context. Remove any secrets or unverified figures."
        )
        return "\n".join(lines)
