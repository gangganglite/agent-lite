import unittest
from contextlib import aclosing
from unittest.mock import patch

from agentcore.agent._agent import Agent
from agentcore.event._event import ModelCallEndEvent, ModelDeltaEvent, ReplyEndEvent
from agentcore.message import TextBlock, UserMsg
from agentcore.middleware._base import MiddlewareBase
from agentcore.middleware._timing import TimingMiddleware
from agentcore.model import ChatResponse
from agentcore.model._base import ChatModelBase
from agentcore.types import ReplyFinishedReason


class EchoModel(ChatModelBase):
    """回显模型实际收到的最后一条消息，便于检验中间件对请求的修改。"""

    async def _call_api(self, model_name, messages, tools=None):
        return ChatResponse(content=messages[-1].content, is_last=True)

    async def _stream_api(self, model_name, messages, tools=None):
        yield ChatResponse(content=messages[-1].content, is_last=False)


class TestMiddleware(unittest.IsolatedAsyncioTestCase):
    def make_agent(self, *middlewares: MiddlewareBase) -> Agent:
        return Agent(
            name="助手",
            system_prompt="回显",
            model=EchoModel("echo"),
            middlewares=list(middlewares),
        )

    async def test_nested_middlewares_wrap_both_entry_points(self) -> None:
        trace = []

        class Record(MiddlewareBase):
            def __init__(self, name):
                self.name = name

            async def on_model_call(self, agent, input_kwargs, next_handler):
                messages = input_kwargs["messages"]
                text = messages[-1].get_text_content()
                trace.append(f"进入{self.name} {text}")
                updated = [*messages[:-1], UserMsg("user", text + self.name)]
                async with aclosing(next_handler(messages=updated)) as source:
                    async for chunk in source:
                        yield chunk
                trace.append(f"退出{self.name}")

        for stream in (False, True):
            with self.subTest(stream=stream):
                trace.clear()
                agent = self.make_agent(Record("A"), Record("B"))
                if stream:
                    items = [
                        e async for e in agent.reply_stream("问", yield_final_msg=True)
                    ]
                    reply = items[-1]
                else:
                    reply = await agent.reply("问")
                self.assertEqual(trace, ["进入A 问", "进入B 问A", "退出B", "退出A"])
                self.assertEqual(reply.get_text_content(), "问AB")
                self.assertEqual(agent.state.context[0].get_text_content(), "问")

    async def test_timing_excludes_consumer_wait(self) -> None:
        agent = self.make_agent(TimingMiddleware())
        # 分别读取增量、完整响应、流结束，三段等待各 1 秒，间隔由消费端占用。
        with (
            patch(
                "agentcore.middleware._timing.perf_counter",
                side_effect=[0, 1, 10, 11, 20, 21],
            ),
            self.assertLogs("agentcore.middleware._timing", level="INFO") as logs,
        ):
            items = [e async for e in agent.reply_stream("你好", yield_final_msg=True)]
        self.assertEqual(items[-1].get_text_content(), "你好")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("echo 本次调用耗时 3.000 秒", logs.records[0].getMessage())

    async def test_close_after_delta_runs_cleanup_without_saving(self) -> None:
        agent = self.make_agent(TimingMiddleware())
        with self.assertLogs("agentcore.middleware._timing", level="INFO") as logs:
            async with aclosing(agent.reply_stream("你好")) as stream:
                async for item in stream:
                    if isinstance(item, ModelDeltaEvent):
                        break
        self.assertIsInstance(item, ModelDeltaEvent)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(agent.state.context, [])

    async def test_invalid_middleware_output_closes_with_error(self) -> None:
        class InvalidStream(MiddlewareBase):
            def __init__(self, chunks):
                self.chunks = chunks

            async def on_model_call(self, agent, input_kwargs, next_handler):
                for chunk in self.chunks:
                    yield chunk

        delta = ChatResponse(content=[TextBlock(text="半句")], is_last=False)
        final = ChatResponse(content=[TextBlock(text="完整")], is_last=True)
        for chunks, error in (
            ([delta], "模型流缺少完整响应"),
            ([final, delta], "完整响应后又收到了其他数据"),
        ):
            with self.subTest(error=error):
                agent = self.make_agent(InvalidStream(chunks))
                events = []
                with self.assertRaisesRegex(RuntimeError, error):
                    async for item in agent.reply_stream("你好", yield_final_msg=True):
                        events.append(item)
                self.assertIsInstance(events[-2], ModelCallEndEvent)
                self.assertIsNone(events[-2].finished_reason)
                self.assertIsInstance(events[-1], ReplyEndEvent)
                self.assertIs(events[-1].finished_reason, ReplyFinishedReason.ERROR)
                self.assertEqual(agent.state.context, [])
