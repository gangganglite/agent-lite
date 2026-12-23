import asyncio
import unittest
from contextlib import aclosing
from tempfile import TemporaryDirectory

from agentcore.agent import Agent, ContextConfig
from agentcore.app.storage import FileStorage
from agentcore.event._event import ModelDeltaEvent
from agentcore.message import (
    AssistantMsg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentcore.model import ChatResponse, FinishedReason
from agentcore.model._base import ChatModelBase
from agentcore.model._model_usage import ChatUsage
from agentcore.tool import FunctionTool, ToolChunk, ToolResponse


def response(text, reason=FinishedReason.COMPLETED):
    return ChatResponse(
        content=[TextBlock(text=text)],
        is_last=True,
        finished_reason=reason,
        usage=ChatUsage(input_tokens=10, output_tokens=2, time=0.1),
    )


class ScriptModel(ChatModelBase):
    def __init__(self, *outputs):
        super().__init__("offline", context_size=1000)
        self.outputs = iter(outputs)
        self.calls = []

    async def _call_api(self, model_name, messages, tools=None):
        # 记录发出时的内容，避免后续追加的工具结果影响断言。
        self.calls.append(
            (
                [m.model_copy(update={"content": list(m.content)}) for m in messages],
                tools,
            )
        )
        output = next(self.outputs)
        if isinstance(output, BaseException):
            raise output
        return output

    async def _stream_api(self, model_name, messages, tools=None):
        result = await self._call_api(model_name, messages, tools)
        yield ChatResponse(content=result.content, is_last=False)


def make_agent(*outputs):
    agent = Agent(
        "助手",
        "sys!",
        ScriptModel(*outputs),
        context_config=ContextConfig(
            trigger_ratio=0.6,
            reserve_ratio=0.15,
            compression_prompt="汇总",
        ),
    )
    agent.state.context = [
        UserMsg("user", "Q" * 1200),
        AssistantMsg("助手", "A" * 1200),
        UserMsg("user", "算 2 + 3"),
        AssistantMsg(
            "助手",
            [
                ToolCallBlock(id="a", name="add", input='{"a":2,"b":3}'),
                ToolResultBlock(id="a", name="add", output="5"),
                TextBlock(text="结果是 5"),
            ],
        ),
    ]
    return agent


class TestCompressContext(unittest.IsolatedAsyncioTestCase):
    def test_config(self):
        with self.assertRaises(ValueError):
            ContextConfig(reserve_ratio=0.8)
        with self.assertRaises(ValueError):
            ContextConfig(trigger_ratio=0.91)

    async def test_count(self):
        model = ScriptModel()
        msg = AssistantMsg(
            "助手",
            [
                TextBlock(text="中a"),
                ThinkingBlock(thinking="abcd"),
                ToolCallBlock(id="x", name="f", input="1234"),
                ToolResultBlock(id="x", name="f", output="5678"),
            ],
        )
        self.assertEqual(await model.count_tokens([msg]), 4)
        self.assertGreater(await model.count_tokens([msg], [{"type": "function"}]), 4)

    async def test_temporary_config(self):
        agent = make_agent(response("摘要"))
        original = agent.context_config
        await agent.compress_context(ContextConfig(trigger_ratio=0.9))
        self.assertFalse(agent.model.calls)
        await agent.compress_context()
        self.assertIs(agent.context_config, original)
        self.assertEqual(len(agent.model.calls), 1)

    async def test_below_and_equal(self):
        agent = make_agent(response("摘要"))
        agent.state.context = [
            UserMsg("user", "q" * 2388),
            AssistantMsg("助手", "abcd"),
        ]
        await agent.compress_context()
        self.assertFalse(agent.model.calls)
        agent.state.context[0] = UserMsg("user", "q" * 2392)
        await agent.compress_context()
        self.assertEqual(len(agent.model.calls), 1)
        self.assertEqual([m.get_text_content() for m in agent.state.context], ["abcd"])

    async def test_summary_history_and_usage(self):
        agent = make_agent(response("历史摘要"), response("新回答"))
        agent.state.summary = [TextBlock(text="上次摘要")]
        recent = agent.state.context[-2:]
        reply = await agent.reply("本轮问题")
        (prompt, tools), (actual, _) = agent.model.calls
        self.assertIsNone(tools)
        self.assertEqual(prompt[1].get_text_content(), "上次摘要")
        self.assertEqual(prompt[-1].get_text_content(), "汇总")
        self.assertEqual(len(prompt), 5)
        self.assertEqual(
            [m.role for m in actual], ["system", "user", "user", "assistant", "user"]
        )
        self.assertEqual(actual[1].get_text_content(), agent.state.summary)
        self.assertEqual(actual[2:4], recent)
        self.assertEqual(actual[-1].get_text_content(), "本轮问题")
        self.assertEqual(agent.state.context[:2], recent)
        self.assertEqual(len(agent.state.context), 4)
        self.assertEqual(reply.usage.input_tokens, 20)

    async def test_tool_result_triggers_second_check(self):
        tool = ChatResponse(
            content=[ToolCallBlock(id="x", name="f", input="{}")], is_last=True
        )
        agent = make_agent(tool, response("摘要"), response("回答"))
        agent.context_config.reserve_ratio = 0.3
        agent.state.context = [UserMsg("user", "q" * 2000), AssistantMsg("助手", "a")]

        async def execute(call):
            yield ToolChunk(
                content=[TextBlock(text="x" * 800)],
                is_last=False,
            )
            yield ToolResponse(
                id=call.id,
                content=[TextBlock(text="x" * 800)],
            )

        await agent.toolkit.add_tool(
            FunctionTool(lambda: None, name="f", is_read_only=True)
        )
        agent._execute_tool_call = execute
        await agent.reply("本轮")
        self.assertEqual(len(agent.model.calls), 3)
        self.assertEqual(agent.model.calls[1][0][-1].get_text_content(), "汇总")
        self.assertFalse(any(m.get_tool_calls() for m in agent.model.calls[1][0]))
        self.assertEqual(agent.model.calls[2][0][-1].content[1].id, "x")

    async def test_split_across_multiple_tool_calls(self):
        agent = make_agent()
        blocks = [
            TextBlock(text="old"),
            ToolCallBlock(id="a", name="f", input="{}"),
            ToolCallBlock(id="b", name="f", input="{}"),
            ToolResultBlock(id="a", name="f", output="A" * 320),
            ToolResultBlock(id="b", name="f", output="B" * 320),
            TextBlock(text="last"),
        ]
        msg = AssistantMsg("助手", blocks)
        agent.state.context = [msg]
        older, recent = await agent._split_context_for_compression(100, [])
        self.assertEqual(older[0].content, blocks[:-1])
        self.assertEqual(recent[0].content, blocks[-1:])
        self.assertEqual(msg.content, blocks)
        self.assertEqual(recent[0].id, msg.id)

    async def test_unfinished_call_protects_overlapping_batch(self):
        agent = make_agent(response("摘要"))
        blocks = [
            ToolCallBlock(id="a", name="f", input="{}"),
            ToolCallBlock(id="b", name="f", input="{}"),
            ToolResultBlock(id="a", name="f", output="A" * 1000),
        ]
        agent.state.context = [UserMsg("user", "q" * 2400)]
        agent.state.append_context(agent.name, blocks)
        await agent.compress_context()
        self.assertEqual(agent.state.context[0].content, blocks)
        self.assertFalse(any(m.get_tool_calls() for m in agent.model.calls[0][0]))
        self.assertEqual(agent.state.get_unfinished_tool_calls(agent.name), [blocks[1]])

    async def test_partial_current_reply_survives_and_accepts_more_blocks(self):
        def fetch(n: int) -> str:
            return "x" * (2000 if n == 1 else 260)

        def call(n):
            return ChatResponse(
                content=[ToolCallBlock(id=str(n), name="fetch", input=f'{{"n": {n}}}')],
                is_last=True,
                usage=ChatUsage(input_tokens=5, output_tokens=3, time=0.1),
            )

        agent = make_agent(call(1), call(2), response("第一步完成"), response("完成"))
        agent.state.context = []
        await agent.toolkit.add_tool(FunctionTool(fetch, is_read_only=True))
        reply = await agent.reply("查两次")
        compressed = agent.model.calls[2][0][-2]
        self.assertEqual([c.id for c in compressed.get_tool_calls()], ["1"])
        self.assertEqual([b.id for b in reply.content[:2]], ["2", "2"])
        self.assertEqual(reply.get_text_content(), "完成")
        self.assertEqual(reply.usage.input_tokens, 30)
        self.assertEqual(reply.id, compressed.id)
        self.assertIs(reply, agent.state.get_reply_message(agent.name))
        self.assertEqual(agent.state.cur_iter, 2)

    async def test_multiple_compressions_merge_summaries(self):
        def fetch() -> str:
            return "x" * 2500

        calls = [
            ChatResponse(
                content=[ToolCallBlock(id=i, name="fetch", input="{}")], is_last=True
            )
            for i in ("a", "b")
        ]
        agent = make_agent(
            calls[0], response("摘要一"), calls[1], response("摘要二"), response("最终")
        )
        agent.state.context = []
        await agent.toolkit.add_tool(FunctionTool(fetch, is_read_only=True))
        reply = await agent.reply("查数据")
        self.assertEqual(len(agent.model.calls), 5)
        self.assertIn("摘要一", agent.model.calls[3][0][1].get_text_content())
        self.assertIn("摘要二", agent.state.summary)
        self.assertEqual(reply.usage.input_tokens, 30)
        self.assertEqual(agent.state.context, [reply])

    async def test_cancel_during_summary(self):
        agent = make_agent(asyncio.CancelledError())
        original = agent.state.model_dump()
        with self.assertRaises(asyncio.CancelledError):
            await agent.reply("继续")
        self.assertEqual(agent.state.model_dump(), original)

    async def test_summary_batches_keep_pairs_and_merge_usage(self):
        def pair(key):
            return [
                ToolCallBlock(id=key, name="f", input="{}"),
                ToolResultBlock(id=key, name="f", output="x" * 2300),
            ]

        agent = make_agent(response("第一批"), response("合并完成"), response("回答"))
        agent.state.context = [
            UserMsg("user", "初始请求"),
            AssistantMsg("助手", pair("a") + pair("b")),
        ]
        reply = await agent.reply("下一问")
        first, second, actual = [messages for messages, _ in agent.model.calls]
        for prompt, key in [(first, "a"), (second, "b")]:
            self.assertLess(
                await agent.model.count_tokens(prompt), agent.model.context_size
            )
            self.assertEqual([b.id for b in prompt[-2].content], [key, key])
        self.assertIn("第一批", second[1].get_text_content())
        self.assertIn("合并完成", actual[1].get_text_content())
        self.assertEqual(actual[-1].get_text_content(), "下一问")
        self.assertEqual(reply.usage.input_tokens, 30)

    async def test_second_batch_failure_keeps_original_state(self):
        agent = make_agent(response("第一批"), response("", FinishedReason.LENGTH))
        agent.state.context = [
            UserMsg("user", "q" * 2600),
            AssistantMsg("助手", "a" * 2600),
        ]
        original = agent.state.model_dump()
        with self.assertRaisesRegex(RuntimeError, "摘要"):
            await agent.compress_context()
        self.assertEqual(len(agent.model.calls), 2)
        self.assertEqual(agent.state.model_dump(), original)

    async def test_oversized_pair_is_not_split(self):
        agent = make_agent()
        agent.state.context = [
            AssistantMsg(
                "助手",
                [
                    ToolCallBlock(id="a", name="f", input="{}"),
                    ToolResultBlock(id="a", name="f", output="x" * 4000),
                ],
            )
        ]
        original = agent.state.model_dump()
        with self.assertRaisesRegex(ValueError, "整组工具调用"):
            await agent.compress_context()
        self.assertFalse(agent.model.calls)
        self.assertEqual(agent.state.model_dump(), original)

    async def test_no_concurrent_replies(self):
        agent = make_agent()
        original = agent.state.model_dump()
        async with aclosing(agent.reply_stream("第一问")) as stream:
            await anext(stream)
            with self.assertRaisesRegex(RuntimeError, "同时"):
                await agent.reply("第二问")
        self.assertEqual(agent.state.model_dump(), original)

    async def test_invalid_summary(self):
        for result in [
            response(""),
            response("半句", FinishedReason.LENGTH),
            response("过滤", FinishedReason.CONTENT_FILTER),
            response("中断", FinishedReason.INTERRUPTED),
            response("x" * 3300),
            RuntimeError("网络异常"),
            ChatResponse(
                content=[ToolCallBlock(id="1", name="f", input="{}")], is_last=True
            ),
        ]:
            with self.subTest(result=type(result).__name__):
                agent = make_agent(result)
                original = agent.state.model_dump()
                with self.assertRaises(RuntimeError):
                    await agent.compress_context()
                self.assertEqual(agent.state.model_dump(), original)

    async def test_unpaired(self):
        agent = make_agent()
        agent.state.context[-1].content.pop(0)
        with self.assertRaisesRegex(ValueError, "未配对"):
            await agent.compress_context()
        self.assertFalse(agent.model.calls)

    async def test_oversized_current_turn(self):
        agent = make_agent()
        original = agent.state.model_dump()
        with self.assertRaises(ValueError):
            await agent.reply("Q" * 4000)
        self.assertEqual(agent.state.model_dump(), original)
        self.assertFalse(agent.model.calls)

    async def test_reply_error_after_summary(self):
        agent = make_agent(response("摘要"), RuntimeError("失败"))
        original = agent.state.model_dump()
        with self.assertRaisesRegex(RuntimeError, "失败"):
            await agent.reply("继续")
        self.assertEqual(agent.state.model_dump(), original)

    async def test_failed_reasoning_after_tool_compression_restores_previous_reply(
        self,
    ):
        def fetch() -> str:
            return "x" * 2500

        tool = ChatResponse(
            content=[ToolCallBlock(id="call", name="fetch", input="{}")],
            is_last=True,
        )
        agent = make_agent(response("上一轮回答"), tool, response("摘要"), EOFError())
        agent.state.context = []
        await agent.toolkit.add_tool(FunctionTool(fetch, is_read_only=True))
        previous = await agent.reply("上一问")
        original = agent.state.model_dump()
        with self.assertRaises(EOFError):
            await agent.reply("取数")
        self.assertEqual(agent.state.model_dump(), original)
        self.assertIs(agent.state.get_reply_message(), previous)
        self.assertIn("摘要", agent.model.calls[-1][0][1].get_text_content())

    async def test_close_after_delta(self):
        agent = make_agent(response("摘要"), response("回答"))
        original = agent.state.model_dump()
        async with aclosing(agent.reply_stream("继续")) as stream:
            async for event in stream:
                if isinstance(event, ModelDeltaEvent):
                    break
        self.assertEqual(agent.state.model_dump(), original)

    async def test_storage(self):
        agent = make_agent(response("摘要"))
        await agent.compress_context()
        with TemporaryDirectory() as folder:
            await FileStorage(folder).upsert_session("u", "a", state=agent.state)
            saved = await FileStorage(folder).get_session(
                "u", "a", agent.state.session_id
            )
            restored = Agent(
                "助手", "sys!", ScriptModel(response("继续")), state=saved.state
            )
            await restored.reply("下一问")
            messages, _ = restored.model.calls[0]
            self.assertEqual(messages[1].get_text_content(), agent.state.summary)
            self.assertEqual(messages[2:4], agent.state.context)
            self.assertEqual(messages[-1].get_text_content(), "下一问")
