"""Permission rule evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._types import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionRule,
)

if TYPE_CHECKING:
    from agentcore.tool import ToolBase


class PermissionEngine:
    """Evaluate tool permissions using the AgentScope decision order."""

    def __init__(self, context: PermissionContext) -> None:
        self.context = context

    def add_rule(self, rule: PermissionRule) -> None:
        """Add a rule to the matching behavior bucket once."""
        if rule.behavior == PermissionBehavior.PASSTHROUGH:
            raise ValueError("PASSTHROUGH 不能作为会话权限规则")
        buckets = {
            PermissionBehavior.ALLOW: self.context.allow_rules,
            PermissionBehavior.DENY: self.context.deny_rules,
            PermissionBehavior.ASK: self.context.ask_rules,
        }
        rules = buckets[rule.behavior].setdefault(rule.tool_name, [])
        if rule not in rules:
            rules.append(rule)

    async def check_permission(
        self,
        tool: ToolBase,
        tool_input: dict[str, Any],
    ) -> PermissionDecision:
        """Return the effective permission for one tool invocation.

        Evaluation order is deny rules, ask rules, read-only fast path, the
        tool's own decision, allow rules, and finally the mode fallback.
        """
        ctx = self.context

        if ctx.deny_rules.get(tool.name):
            return PermissionDecision(
                PermissionBehavior.DENY,
                f"工具 {tool.name} 被权限规则禁止",
                decision_reason="deny_rule",
            )

        if ctx.ask_rules.get(tool.name):
            return self._fallback(
                tool.name,
                PermissionBehavior.DENY
                if ctx.mode == PermissionMode.DONT_ASK
                else PermissionBehavior.ASK,
                "权限规则要求人工确认",
                "ask_rule",
            )

        if await tool.check_read_only(tool_input):
            return PermissionDecision(
                PermissionBehavior.ALLOW,
                f"工具 {tool.name} 是只读工具，允许执行",
                decision_reason="read_only",
            )

        tool_decision = await tool.check_permissions(tool_input, ctx)
        if tool_decision.behavior in (
            PermissionBehavior.ALLOW,
            PermissionBehavior.DENY,
        ):
            return tool_decision

        if ctx.allow_rules.get(tool.name):
            return PermissionDecision(
                PermissionBehavior.ALLOW,
                f"工具 {tool.name} 命中允许规则",
                decision_reason="allow_rule",
            )

        behavior = (
            PermissionBehavior.DENY
            if ctx.mode == PermissionMode.DONT_ASK
            else PermissionBehavior.ASK
        )
        return self._fallback(
            tool.name,
            behavior,
            f"工具 {tool.name} 需要人工确认"
            if behavior == PermissionBehavior.ASK
            else f"工具 {tool.name} 在无人确认模式下被拒绝",
            "mode_fallback",
        )

    @staticmethod
    def _fallback(
        tool_name: str,
        behavior: PermissionBehavior,
        message: str,
        reason: str,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=behavior,
            message=message,
            decision_reason=reason,
            suggested_rules=(
                [
                    PermissionRule(
                        tool_name=tool_name,
                        behavior=PermissionBehavior.ALLOW,
                        source="suggestion",
                    )
                ]
                if behavior == PermissionBehavior.ASK
                else None
            ),
        )
