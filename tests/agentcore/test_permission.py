import unittest
from contextlib import aclosing
from tempfile import TemporaryDirectory

from agentcore.agent import Agent
from agentcore.app.storage import FileStorage
from agentcore.event import (
    ConfirmResult,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireUserConfirmEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentcore.message import (
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentcore.model import ChatResponse
from agentcore.model._model_usage import ChatUsage
from agentcore.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentcore.state import AgentState
from agentcore.tool import FunctionTool, Toolkit
from agentcore.types import ReplyFinishedReason
from tests.agentcore.test_compress_context import ScriptModel, response


def batch(*names):
    return ChatResponse(
        content=[
            ToolCallBlock(id=f"t{i}", name=n, input='{"x":3}')
            for i, n in enumerate(names)
        ],
        is_last=True,
        usage=ChatUsage(input_tokens=22, output_tokens=3, time=0.1),
    )


def decision(agent, confirmed=True):
    call = agent.state.get_awaiting_tool_calls(agent.name)[0].model_copy()
    return UserConfirmResultEvent(
        reply_id=agent.state.reply_id,
        confirm_results=[ConfirmResult(confirmed=confirmed, tool_call=call)],
    )


class TestPermission(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.executed = []
        self.tools = Toolkit()

        def read(x: int):
            self.executed.append("read")
            return x

        def export(x: int):
            self.executed.append("export")
            return x

        await self.tools.add_tool(FunctionTool(read, is_read_only=True))
        await self.tools.add_tool(FunctionTool(export))

    def make(self, *outputs, state=None):
        return Agent(
            "助手", "sys", ScriptModel(*outputs), toolkit=self.tools, state=state
        )

    async def test_default_and_priority(self):
        engine = PermissionEngine(PermissionContext())
        tool = await self.tools.get_tool("export")
        self.assertEqual(
            (await engine.check_permission(tool, {})).behavior, PermissionBehavior.ASK
        )
        for behavior in [
            PermissionBehavior.ALLOW,
            PermissionBehavior.ASK,
            PermissionBehavior.DENY,
        ]:
            engine.add_rule(PermissionRule(tool_name="export", behavior=behavior))
            self.assertEqual(
                (await engine.check_permission(tool, {})).behavior, behavior
            )

    async def test_dont_ask(self):
        agent = self.make(batch("export"), response("拒绝"))
        agent.state.permission_context.mode = PermissionMode.DONT_ASK
        reply = await agent.reply("导出")
        self.assertEqual(self.executed, [])
        self.assertEqual(reply.content[1].state, ToolResultState.DENIED)

    async def test_explicit_deny_cannot_be_overridden(self):
        tool = FunctionTool(
            lambda: None,
            name="x",
            permission=PermissionDecision(PermissionBehavior.DENY, "禁止"),
        )
        engine = PermissionEngine(PermissionContext())
        engine.add_rule(PermissionRule(tool_name="x", behavior="allow"))
        self.assertEqual(
            (await engine.check_permission(tool, {})).behavior, PermissionBehavior.DENY
        )

    async def test_park_and_restart(self):
        agent = self.make(batch("read", "export"))
        events = [e async for e in agent.reply_stream("测试")]
        self.assertIsInstance(events[-1], RequireUserConfirmEvent)
        self.assertFalse(any(isinstance(e, ReplyEndEvent) for e in events))
        self.assertEqual(self.executed, ["read"])
        self.assertEqual(agent.state.cur_iter, 0)
        self.assertEqual(
            agent.state.get_reply_message().content[1].state, ToolCallState.ASKING
        )
        rid = agent.state.reply_id
        with TemporaryDirectory() as folder:
            await FileStorage(folder).upsert_session("u", "a", state=agent.state)
            saved = await FileStorage(folder).get_session(
                "u", "a", agent.state.session_id
            )
            new = self.make(response("完成"), state=saved.state)
            result = decision(new)
            continued = [
                e async for e in new.reply_stream(result, yield_final_msg=True)
            ]
        self.assertFalse(any(isinstance(e, ReplyStartEvent) for e in continued))
        self.assertEqual(sum(isinstance(e, ReplyEndEvent) for e in continued), 1)
        self.assertEqual(
            [e.call_no for e in continued if isinstance(e, ModelCallStartEvent)], [2]
        )
        self.assertEqual(self.executed, ["read", "export"])
        self.assertEqual(new.state.reply_id, rid)
        self.assertEqual(new.state.cur_iter, 1)
        self.assertEqual(len(new.state.context), 2)
        self.assertEqual(continued[-1].get_text_content(), "完成")
        with self.assertRaises(ValueError):
            await new.reply(result)
        self.assertEqual(self.executed, ["read", "export"])

    async def test_reject_and_continue(self):
        agent = self.make(batch("export"), response("改用预览"))
        waiting = await agent.reply("导出")
        self.assertIsNone(waiting.finished_reason)
        reply = await agent.reply(decision(agent, False))
        self.assertEqual(reply.usage.input_tokens, 32)
        self.assertEqual(reply.content[1].state, ToolResultState.DENIED)
        self.assertEqual(reply.finished_reason, ReplyFinishedReason.COMPLETED)
        self.assertEqual(self.executed, [])

    async def test_abort_whole_batch(self):
        agent = self.make(batch("export", "read"))
        await agent.reply("测试")
        reply = await agent.reply(UserInterruptEvent(reply_id=agent.state.reply_id))
        self.assertEqual(reply.finished_reason, ReplyFinishedReason.INTERRUPTED)
        self.assertEqual(
            [b.state for b in reply.content if isinstance(b, ToolResultBlock)],
            [ToolResultState.INTERRUPTED] * 2,
        )
        self.assertFalse(agent.state.get_unfinished_tool_calls("助手"))
        self.assertEqual(len(agent.model.calls), 1)
        self.assertFalse(self.executed)

    async def test_stale_and_modified_events(self):
        agent = self.make(batch("export"))
        await agent.reply("测试")
        original = agent.state.model_dump()
        changed = decision(agent)
        changed.confirm_results[0].tool_call.input = '{"x":99}'
        wrong = decision(agent)
        wrong.confirm_results[0].tool_call.id = "wrong"
        for inp in [
            "下一问",
            UserMsg(name="user", content="下一问"),
            [UserMsg(name="user", content="下一问")],
            UserInterruptEvent(reply_id="wrong"),
            changed,
            wrong,
            UserConfirmResultEvent(agent.state.reply_id, []),
            UserConfirmResultEvent("wrong", decision(agent).confirm_results),
        ]:
            with self.assertRaises(ValueError):
                await agent.reply(inp)
            self.assertEqual(agent.state.model_dump(), original)
            self.assertFalse(self.executed)

    async def test_policy_rechecked(self):
        agent = self.make(batch("export"), response("取消"))
        await agent.reply("测试")
        PermissionEngine(agent.state.permission_context).add_rule(
            PermissionRule(tool_name="export", behavior="deny")
        )
        reply = await agent.reply(decision(agent))
        self.assertEqual(reply.content[1].state, ToolResultState.DENIED)
        self.assertFalse(self.executed)

    async def test_two_confirmations(self):
        agent = self.make(batch("export", "export"), response("完成"))
        await agent.reply("测试")
        first = decision(agent)
        await agent.reply(first)
        self.assertEqual(agent.state.cur_iter, 0)
        self.assertEqual(len(agent.model.calls), 1)
        with self.assertRaises(ValueError):
            await agent.reply(first)
        await agent.reply(decision(agent))
        self.assertEqual(agent.state.cur_iter, 1)
        self.assertEqual(self.executed, ["export", "export"])

    async def test_duplicate_id(self):
        msg = batch("read", "read")
        msg.content[1].id = msg.content[0].id
        agent = self.make(msg)
        with self.assertRaises(ValueError):
            await agent.reply("测试")
        self.assertFalse(self.executed)

    async def test_close_on_ask(self):
        agent = self.make(batch("export"))
        async with aclosing(agent.reply_stream("测试")) as stream:
            async for event in stream:
                if isinstance(event, RequireUserConfirmEvent):
                    event.tool_calls[0].input = "{}"
                    break
        self.assertTrue(agent.state.has_awaiting_tool_calls())
        self.assertEqual(agent.state.get_awaiting_tool_calls()[0].input, '{"x":3}')
        self.assertFalse(self.executed)

    async def test_failed_model_after_approval(self):
        agent = self.make(batch("export"), EOFError())
        await agent.reply("测试")
        event = decision(agent)
        with self.assertRaises(EOFError):
            await agent.reply(event)
        self.assertEqual(self.executed, ["export"])
        self.assertEqual(
            agent.state.get_reply_message().finished_reason, ReplyFinishedReason.ERROR
        )
        with self.assertRaises(ValueError):
            await agent.reply(event)
        self.assertEqual(self.executed, ["export"])

    async def test_v012_snapshot(self):
        state = AgentState.model_validate(
            {
                "context": [
                    {
                        "name": "助手",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_call",
                                "id": "a",
                                "name": "read",
                                "input": "{}",
                            },
                            {
                                "type": "tool_result",
                                "id": "a",
                                "name": "read",
                                "output": "ok",
                            },
                        ],
                        "id": "msg",
                    }
                ],
                "reply_context": {"reply_id": "msg"},
            }
        )
        self.assertFalse(state.get_unfinished_tool_calls("助手"))
        self.assertFalse(state.has_awaiting_tool_calls())

    async def test_save_failure_stops_before_execution(self):
        import main_async

        agent = self.make(batch("export"))
        await agent.reply("导出")

        async def save():
            raise OSError("无法保存")

        with self.assertRaises(OSError):
            await main_async.print_stream(agent, decision(agent), save)
        self.assertFalse(self.executed)

    async def test_waiting_does_not_compress_or_restart_on_fresh_input(self):
        agent = self.make(batch("export"), response("继续"))
        await agent.reply("导出")
        agent.model.context_size = 1
        await agent.compress_context()
        self.assertEqual(len(agent.model.calls), 1)
        self.assertTrue(agent.state.has_awaiting_tool_calls())

    async def test_interrupted_confirmed_call_not_replayed(self):
        agent = self.make(batch("export"))
        await agent.reply("导出")
        event = decision(agent)
        async with aclosing(agent.reply_stream(event)) as stream:
            self.assertIsInstance(await anext(stream), ToolResultStartEvent)
        self.assertFalse(agent.state.has_awaiting_tool_calls())
        self.assertEqual(
            agent.state.get_reply_message().finished_reason,
            ReplyFinishedReason.INTERRUPTED,
        )
        with self.assertRaises(ValueError):
            await agent.reply(event)
        self.assertFalse(self.executed)

    async def test_approval_does_not_reset_iteration_budget(self):
        agent = self.make(batch("export"), batch("read"))
        agent.max_iters = 1
        await agent.reply("导出")
        reply = await agent.reply(decision(agent))
        self.assertEqual(reply.finished_reason, ReplyFinishedReason.EXCEED_MAX_ITERS)
        self.assertEqual(self.executed, ["export"])
        self.assertEqual(agent.state.cur_iter, 1)

    async def test_multiple_approvals_preserve_usage_after_compression(self):
        def preview(x: int):
            self.executed.append("preview")
            return "x" * 2500

        await self.tools.add_tool(FunctionTool(preview))
        agent = self.make(
            batch("preview", "export"), response("摘要"), response("结束")
        )
        agent.model.context_size = 900
        await agent.reply("查数据")
        await agent.reply(decision(agent))
        self.assertEqual(len(agent.model.calls), 1)
        reply = await agent.reply(decision(agent))
        self.assertEqual(self.executed, ["preview", "export"])
        self.assertIn("摘要", agent.state.summary)
        self.assertEqual(reply.usage.input_tokens, 42)
        self.assertEqual(reply.id, agent.state.reply_id)
        self.assertEqual(len(agent.model.calls), 3)
