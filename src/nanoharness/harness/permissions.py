"""Declarative tool risk tiers and permission gateway (L0-L3 fail-closed sandbox)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Mapping


class ToolRiskTier(IntEnum):
    """Four-level declarative risk classification for agent tools."""

    L0_READ_ONLY = 0
    L1_SAFE_WRITE = 1
    L2_EXTERNAL_SIDE_EFFECT = 2
    L3_CONFIRM_REQUIRED = 3


@dataclass(frozen=True)
class PermissionDecision:
    """Result returned by `PermissionGateway.check()`."""

    allowed: bool
    tier: ToolRiskTier
    requires_confirmation: bool = False
    reason: str = ""


class PermissionGateway:
    """Enforces declarative tool risk policies with fail-closed defaults."""

    def __init__(
        self,
        *,
        max_allowed_tier: ToolRiskTier = ToolRiskTier.L2_EXTERNAL_SIDE_EFFECT,
        tier_map: Mapping[str, ToolRiskTier] | None = None,
        allowlist: set[str] | None = None,
        denylist: set[str] | None = None,
        default_unknown_tier: ToolRiskTier = ToolRiskTier.L2_EXTERNAL_SIDE_EFFECT,
    ) -> None:
        """Initialize the permission gateway.

        Args:
            max_allowed_tier: Maximum tier permitted for autonomous execution.
            tier_map: Mapping from tool name to `ToolRiskTier`.
            allowlist: Optional explicit allowlist; if non-empty, only listed tools may execute.
            denylist: Optional explicit denylist; listed tools are always blocked.
            default_unknown_tier: Fail-closed tier assigned to unregistered tool names.
        """
        self.max_allowed_tier = max_allowed_tier
        self.tier_map: dict[str, ToolRiskTier] = dict(tier_map or {})
        self.allowlist: set[str] = set(allowlist or ())
        self.denylist: set[str] = set(denylist or ())
        self.default_unknown_tier = default_unknown_tier

    def register_tier(self, tool_name: str, tier: ToolRiskTier) -> None:
        """Register or update the risk tier for a tool name."""
        self.tier_map[tool_name] = tier

    def get_tier(self, tool_name: str) -> ToolRiskTier:
        """Return the configured risk tier, or the fail-closed default for unknown tools."""
        return self.tier_map.get(tool_name, self.default_unknown_tier)

    def check(self, tool_name: str, *, registered_tier: ToolRiskTier | None = None) -> PermissionDecision:
        """Evaluate whether a tool call may run autonomously or requires confirmation."""
        if registered_tier is None and tool_name not in self.tier_map:
            return PermissionDecision(False, self.default_unknown_tier, reason=f"Unknown tool: {tool_name}")
        tier = self.get_tier(tool_name) if registered_tier is None else max(
            registered_tier, self.tier_map.get(tool_name, registered_tier)
        )
        if tool_name in self.denylist:
            return PermissionDecision(
                allowed=False,
                tier=tier,
                reason=f"Tool '{tool_name}' is explicitly blocked by denylist.",
            )
        if self.allowlist and tool_name not in self.allowlist:
            return PermissionDecision(
                allowed=False,
                tier=tier,
                reason=f"Tool '{tool_name}' is not in the active allowlist.",
            )
        if tier == ToolRiskTier.L3_CONFIRM_REQUIRED:
            if self.max_allowed_tier >= ToolRiskTier.L3_CONFIRM_REQUIRED:
                return PermissionDecision(allowed=True, tier=tier, requires_confirmation=False)
            return PermissionDecision(
                allowed=False,
                tier=tier,
                requires_confirmation=True,
                reason=f"Tool '{tool_name}' is L3_CONFIRM_REQUIRED and requires explicit human approval.",
            )
        if tier > self.max_allowed_tier:
            return PermissionDecision(
                allowed=False,
                tier=tier,
                reason=(
                    f"Tool '{tool_name}' requires {tier.name}, exceeding current sandbox ceiling "
                    f"{self.max_allowed_tier.name}."
                ),
            )
        return PermissionDecision(allowed=True, tier=tier)
