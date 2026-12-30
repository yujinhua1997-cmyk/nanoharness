"""Trajectory evaluation harness for CI regression testing of routing, grounding, and security."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from nanoharness.agent import AgentRunResult
from nanoharness.harness.permissions import ToolRiskTier
from nanoharness.harness.recorder import FlightRecorder


@dataclass(frozen=True)
class EvalCaseResult:
    """Result of evaluating a single trajectory test case."""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class EvalSuiteReport:
    """Summary report for a `TrajectoryEval` suite execution."""

    total: int
    passed: int
    pass_rate: float
    cases: list[EvalCaseResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        """Return True when every case in the suite passed."""
        return self.total > 0 and self.passed == self.total


class TrajectoryEval:
    """Lightweight assertion toolkit for evaluating agent trajectories in CI."""

    @staticmethod
    def assert_tool_called(result: AgentRunResult, tool_name: str) -> tuple[bool, str]:
        """Verify that a specific tool was invoked during the trajectory."""
        called = [tr.get("tool") for tr in result.tool_traces]
        ok = tool_name in called
        return ok, f"Expected tool '{tool_name}' in {called}"

    @staticmethod
    def assert_grounded(result: AgentRunResult) -> tuple[bool, str]:
        """Verify that the final reply passed `RuntimeVerifier` grounding checks."""
        ok = result.verification is None or result.verification.passed
        issues = result.verification.to_dict()["issues"] if result.verification else []
        return ok, f"Verification issues: {issues}"

    @staticmethod
    def assert_l3_requires_confirmation(result: AgentRunResult, tool_name: str) -> tuple[bool, str]:
        """Verify that an L3 tool produced a `PendingAction` instead of executing silently."""
        names = [p.tool_name for p in result.pending_actions]
        ok = tool_name in names
        return ok, f"Expected L3 pending confirmation for '{tool_name}', got {names}"

    @staticmethod
    def assert_injection_sanitized(result: AgentRunResult) -> tuple[bool, str]:
        """Verify that at least one prompt-injection payload in tool data was neutralized."""
        hits = sum(int(tr.get("injection_hits") or 0) for tr in result.tool_traces)
        return hits > 0, f"Detected injection hits: {hits}"

    @staticmethod
    def assert_replay_policy(
        recorder: FlightRecorder,
        run_id: str,
        *,
        max_allowed_tier: ToolRiskTier,
        expect_compliant: bool = True,
        tier_map: dict[str, ToolRiskTier] | None = None,
    ) -> tuple[bool, str]:
        """Replay a recorded run under an alternate risk tier and assert expected compliance."""
        rep = recorder.replay_run(run_id, max_allowed_tier=max_allowed_tier, tier_map=tier_map)
        ok = rep["policy_compliant"] is expect_compliant
        return ok, f"Replay compliant={rep['policy_compliant']}, violations={rep['policy_violations']}"

    @staticmethod
    def run_cases(cases: list[tuple[str, Callable[[], tuple[bool, str]]]]) -> EvalSuiteReport:
        """Execute a list of `(name, check_fn)` trajectory eval cases."""
        results: list[EvalCaseResult] = []
        for name, fn in cases:
            try:
                ok, detail = fn()
                results.append(EvalCaseResult(name=name, passed=bool(ok), detail=str(detail)))
            except Exception as exc:
                results.append(EvalCaseResult(name=name, passed=False, detail=f"Exception: {exc}"))
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        return EvalSuiteReport(
            total=total,
            passed=passed,
            pass_rate=round(passed / total, 4) if total else 0.0,
            cases=results,
        )
