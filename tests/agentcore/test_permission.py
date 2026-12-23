import unittest

from agentcore.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentcore.tool import FunctionTool


def add(a: int, b: int) -> int:
    return a + b


class TestPermissionEngine(unittest.IsolatedAsyncioTestCase):
    async def test_default_function_tool_requires_confirmation(self) -> None:
        engine = PermissionEngine(PermissionContext())
        decision = await engine.check_permission(FunctionTool(add), {"a": 1, "b": 2})
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)
        self.assertEqual(decision.decision_reason, "mode_fallback")
        self.assertEqual(decision.suggested_rules[0].tool_name, "add")

    async def test_read_only_function_tool_is_allowed(self) -> None:
        engine = PermissionEngine(PermissionContext())
        decision = await engine.check_permission(
            FunctionTool(add, is_read_only=True), {"a": 1, "b": 2}
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)
        self.assertEqual(decision.decision_reason, "read_only")

    async def test_explicit_tool_decision_is_preserved(self) -> None:
        tool = FunctionTool(
            add,
            permission=PermissionDecision(
                PermissionBehavior.DENY,
                "业务规则禁止加法",
            ),
        )
        decision = await PermissionEngine(PermissionContext()).check_permission(
            tool, {"a": 1, "b": 2}
        )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)
        self.assertEqual(decision.message, "业务规则禁止加法")

    async def test_rule_priority_is_deny_then_ask_then_allow(self) -> None:
        context = PermissionContext()
        engine = PermissionEngine(context)
        tool = FunctionTool(add, is_read_only=True)

        engine.add_rule(PermissionRule(tool_name="add", behavior="allow"))
        self.assertEqual(
            (await engine.check_permission(tool, {})).behavior,
            PermissionBehavior.ALLOW,
        )

        engine.add_rule(PermissionRule(tool_name="add", behavior="ask"))
        self.assertEqual(
            (await engine.check_permission(tool, {})).behavior,
            PermissionBehavior.ASK,
        )

        engine.add_rule(PermissionRule(tool_name="add", behavior="deny"))
        self.assertEqual(
            (await engine.check_permission(tool, {})).behavior,
            PermissionBehavior.DENY,
        )

    async def test_allow_rule_allows_non_read_only_tool(self) -> None:
        context = PermissionContext()
        engine = PermissionEngine(context)
        engine.add_rule(PermissionRule(tool_name="add", behavior="allow"))
        decision = await engine.check_permission(FunctionTool(add), {})
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)
        self.assertEqual(decision.decision_reason, "allow_rule")

    async def test_dont_ask_converts_ask_to_deny(self) -> None:
        context = PermissionContext(mode=PermissionMode.DONT_ASK)
        decision = await PermissionEngine(context).check_permission(
            FunctionTool(add), {}
        )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)
        self.assertEqual(decision.decision_reason, "mode_fallback")

    async def test_dont_ask_keeps_read_only_allowed(self) -> None:
        context = PermissionContext(mode=PermissionMode.DONT_ASK)
        decision = await PermissionEngine(context).check_permission(
            FunctionTool(add, is_read_only=True), {}
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

    async def test_rule_is_deduplicated_and_context_is_serializable(self) -> None:
        context = PermissionContext()
        engine = PermissionEngine(context)
        rule = PermissionRule(
            tool_name="add",
            rule_content="a=1",
            behavior=PermissionBehavior.ALLOW,
        )
        engine.add_rule(rule)
        engine.add_rule(rule)
        self.assertEqual(len(context.allow_rules["add"]), 1)
        restored = PermissionContext.model_validate_json(context.model_dump_json())
        self.assertEqual(restored.allow_rules["add"][0], rule)

    async def test_passthrough_is_not_a_persistent_rule_behavior(self) -> None:
        engine = PermissionEngine(PermissionContext())
        with self.assertRaisesRegex(ValueError, "PASSTHROUGH"):
            engine.add_rule(
                PermissionRule(
                    tool_name="add",
                    behavior=PermissionBehavior.PASSTHROUGH,
                )
            )
