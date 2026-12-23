import json
import os
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import httpx2
from pydantic import SecretStr

import main_async
from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.event._event import (
    ModelCallEndEvent,
    ModelCallStartEvent,
    ModelDeltaEvent,
    ReplyEndEvent,
    ReplyStartEvent,
)
from agentcore.message import Msg, UserMsg
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.model._model_response import FinishedReason
from agentcore.types import ReplyFinishedReason


class DeepSeekStream(httpx2.AsyncByteStream):
    """逐条发送模拟的 SSE 事件，让 SDK 实际解析流式响应。"""

    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.sent = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            chunk = {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test-model",
                **event,
            }
            self.sent += 1
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"


def delta(text: str | None = None, finish_reason: str | None = None) -> dict:
    return {
        "choices": [
            {"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}
        ]
    }


class TestStream(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests = []
        self.events = [delta("你"), delta("好"), delta(finish_reason="stop")]

        def mock_deepseek(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(json.loads(request.content))
            self.stream = DeepSeekStream(self.events)
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=self.stream,
            )

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(mock_deepseek))
        self.addAsyncCleanup(client.aclose)
        self.model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key=SecretStr("offline-test")),
            model="test-model",
            http_client=client,
        )
        self.agent = Agent(
            name="助手", system_prompt="请用中文回答。", model=self.model
        )

    async def test_incremental_output_and_final_response(self) -> None:
        """首段应立即可读，最后只生成一次完整回复，所有片段共用服务端 ID。"""
        stream = self.model.stream([UserMsg(name="小林", content="打个招呼")])
        first = await anext(stream)
        self.assertEqual(self.stream.sent, 1)
        self.assertEqual(first.get_text_content(), "你")
        chunks = [first] + [chunk async for chunk in stream]

        self.assertEqual(len(self.requests), 1)
        self.assertIs(self.requests[0]["stream"], True)
        self.assertIs(self.requests[0]["stream_options"]["include_usage"], True)
        self.assertEqual(
            [(chunk.get_text_content(), chunk.is_last) for chunk in chunks],
            [("你", False), ("好", False), ("你好", True)],
        )
        self.assertEqual({chunk.id for chunk in chunks}, {"chatcmpl-stream"})
        self.assertIs(chunks[-1].finished_reason, FinishedReason.COMPLETED)
        self.assertIsNone(chunks[-1].usage)

    async def test_trailing_usage(self) -> None:
        """结束标志之后的空 choices 仍可携带用量，不能多输出空文本。"""
        self.events.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 2,
                    "total_tokens": 14,
                    "prompt_cache_hit_tokens": 3,
                },
            }
        )
        chunks = [c async for c in self.model.stream([UserMsg("小林", "你好")])]
        self.assertEqual([c.get_text_content() for c in chunks], ["你", "好", "你好"])
        usage = chunks[-1].usage
        self.assertIsNotNone(usage)
        self.assertEqual(usage.input_tokens, 12)
        self.assertEqual(usage.output_tokens, 2)
        self.assertEqual(usage.cache_input_tokens, 3)
        self.assertGreaterEqual(usage.time, 0)

    async def test_finish_reason_with_last_text(self) -> None:
        """同一片段携带文本和结束原因时，两者都应保留。"""
        for reason, expected in (
            ("length", FinishedReason.LENGTH),
            ("content_filter", FinishedReason.CONTENT_FILTER),
        ):
            with self.subTest(reason=reason):
                self.events = [delta(), delta("你"), delta("好", reason)]
                chunks = [c async for c in self.model.stream([UserMsg("小林", "你好")])]
                self.assertEqual(
                    [c.get_text_content() for c in chunks], ["你", "好", "你好"]
                )
                self.assertIs(chunks[-1].finished_reason, expected)

    async def test_context_saved_once_and_reused(self) -> None:
        """用户输入立即可见，助手只写完整响应，下一轮只携带一份问答。"""
        stream = self.agent.reply_stream("打个招呼")
        events = []
        async for event in stream:
            events.append(event)
            expected = ["打个招呼"]
            if isinstance(event, (ModelCallEndEvent, ReplyEndEvent)):
                expected.append("你好")
            self.assertEqual(
                [m.get_text_content() for m in self.agent.state.context], expected
            )
        self.assertEqual(
            [type(event) for event in events],
            [
                ReplyStartEvent,
                ModelCallStartEvent,
                ModelDeltaEvent,
                ModelDeltaEvent,
                ModelCallEndEvent,
                ReplyEndEvent,
            ],
        )
        chunks = [e.chunk for e in events if isinstance(e, ModelDeltaEvent)]
        self.assertEqual([c.get_text_content() for c in chunks], ["你", "好"])
        self.assertTrue(all(not c.is_last for c in chunks))
        self.assertEqual(len(self.agent.state.context), 2)
        self.assertEqual(
            {e.reply_id for e in events}, {self.agent.state.context[-1].id}
        )
        self.assertIs(events[-2].finished_reason, FinishedReason.COMPLETED)
        self.assertIs(events[-1].finished_reason, ReplyFinishedReason.COMPLETED)

        self.events = [delta("再见", "stop")]
        items = [
            item
            async for item in self.agent.reply_stream("告个别", yield_final_msg=True)
        ]
        self.assertIsInstance(items[-2], ReplyEndEvent)
        self.assertIsInstance(items[-1], Msg)
        self.assertEqual(sum(isinstance(i, Msg) for i in items), 1)
        self.assertEqual(items[-1].id, items[-2].reply_id)
        self.assertNotEqual(items[-1].id, events[-1].reply_id)
        self.assertEqual(items[-1].get_text_content(), "再见")
        self.assertEqual(
            self.requests[1]["messages"],
            [
                {"role": "system", "content": "请用中文回答。"},
                {"role": "user", "content": "打个招呼"},
                {"role": "assistant", "content": "你好", "reasoning_content": ""},
                {"role": "user", "content": "告个别"},
            ],
        )
        self.assertEqual(len(self.agent.state.context), 4)
        self.assertEqual(self.agent.state.context[-1].get_text_content(), "再见")

    async def test_interrupted_reply_keeps_previous_turn(self) -> None:
        """缺少 finish_reason 时，即使收到部分文本也不保存本轮消息。"""
        previous = [e async for e in self.agent.reply_stream("打个招呼")]
        self.assertIs(previous[-1].finished_reason, ReplyFinishedReason.COMPLETED)
        self.events = [delta("半句")]
        events = []
        with self.assertRaises(EOFError):
            async for event in self.agent.reply_stream(
                "再说一句", yield_final_msg=True
            ):
                events.append(event)
        self.assertEqual(
            [type(e) for e in events],
            [
                ReplyStartEvent,
                ModelCallStartEvent,
                ModelDeltaEvent,
                ModelCallEndEvent,
                ReplyEndEvent,
            ],
        )
        self.assertEqual(events[2].chunk.get_text_content(), "半句")
        self.assertIsNone(events[-2].finished_reason)
        self.assertIs(events[-1].finished_reason, ReplyFinishedReason.ERROR)
        self.assertEqual(
            [msg.get_text_content() for msg in self.agent.state.context],
            ["打个招呼", "你好"],
        )

    async def test_empty_reply_is_not_saved(self) -> None:
        self.events = [delta(), delta("", "stop")]
        events = []
        with self.assertRaisesRegex(ValueError, "模型没有返回有效的回复内容"):
            async for event in self.agent.reply_stream(
                "打个招呼", yield_final_msg=True
            ):
                events.append(event)
        self.assertIsInstance(events[-1], ReplyEndEvent)
        self.assertIs(events[-1].finished_reason, ReplyFinishedReason.ERROR)
        self.assertEqual(self.agent.state.context, [])

    async def test_cli_prints_reply_once(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            await main_async.print_stream(self.agent, "打个招呼")
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "[回复开始] 助手",
                "[模型开始 #1] test-model",
                "助手：你好",
                "[模型结束 #1] completed",
                "[回复结束] 结束原因：completed",
            ],
        )

    async def test_cli_streams_only_visible_text_across_lines(self) -> None:
        """推理增量不显示，换行后的正文继续同一条回复。"""
        thinking = delta()
        thinking["choices"][0]["delta"]["reasoning_content"] = "内部推理"
        self.events = [thinking, delta("第一行\n"), delta("第二行\n", "stop")]
        output = StringIO()
        with redirect_stdout(output):
            await main_async.print_stream(self.agent, "分两行回答")
        self.assertNotIn("内部推理", output.getvalue())
        self.assertEqual(output.getvalue().count("助手："), 1)
        self.assertIn("助手：第一行\n第二行\n[模型结束 #1]", output.getvalue())


class TestStreamCLI(unittest.TestCase):
    def test_continue_after_interruption_and_quit(self) -> None:
        """空白输入不发请求，中断后可继续对话，退出时释放连接。"""
        requests = []
        replies = iter([[delta("半句")], [delta("你好", "stop")]])

        def mock_deepseek(request: httpx2.Request) -> httpx2.Response:
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DeepSeekStream(next(replies)),
            )

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(mock_deepseek))

        def create_model(**kwargs):
            return DeepSeekChatModel(http_client=client, **kwargs)

        storage_dir = tempfile.TemporaryDirectory()
        self.addCleanup(storage_dir.cleanup)
        file_storage = main_async.FileStorage
        output = StringIO()
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline-test"}, clear=True),
            patch.object(main_async.dotenv, "load_dotenv"),
            patch.object(main_async, "DeepSeekChatModel", create_model),
            patch.object(
                main_async,
                "FileStorage",
                side_effect=lambda _: file_storage(storage_dir.name),
            ),
            patch("builtins.input", side_effect=["  ", "第一问", "第二问", "quit"]),
            redirect_stdout(output),
        ):
            main_async.main()

        self.assertTrue(client.is_closed)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["messages"][-1]["content"], "第一问")
        self.assertEqual(len(requests[1]["messages"]), 2)
        self.assertEqual(requests[1]["messages"][-1]["content"], "第二问")
        self.assertIn("连接中断", output.getvalue())
        self.assertIn("[回复结束] 结束原因：error", output.getvalue())
        self.assertIn("[回复结束] 结束原因：completed", output.getvalue())
        self.assertEqual(output.getvalue().count("[计时]"), 2)
        for text, result in (("半句", "请求失败"), ("你好", "completed")):
            self.assertRegex(
                output.getvalue(),
                rf"助手：{text}\n\[计时\] 模型 deepseek-flash 本次调用耗时 \d+\.\d{{3}} 秒\n"
                rf"\[模型结束 #1\] {result}",
            )
        self.assertEqual(output.getvalue().count("[会话已保存]"), 1)

    def test_session_is_restored_across_cli_runs(self) -> None:
        """同一 session_id 在两次 CLI 启动之间恢复历史上下文。"""
        requests = []
        replies = iter(
            [
                [delta("你叫小林。"), delta(finish_reason="stop")],
                [delta("根据历史，你叫小林。"), delta(finish_reason="stop")],
            ]
        )
        clients = []

        def mock_deepseek(request: httpx2.Request) -> httpx2.Response:
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DeepSeekStream(next(replies)),
            )

        def create_model(**kwargs):
            client = httpx2.AsyncClient(transport=httpx2.MockTransport(mock_deepseek))
            clients.append(client)
            return DeepSeekChatModel(http_client=client, **kwargs)

        with tempfile.TemporaryDirectory() as storage_dir:
            file_storage = main_async.FileStorage
            outputs = []
            for question in ("我叫小林", "我叫什么？"):
                output = StringIO()
                with (
                    patch.dict(
                        os.environ,
                        {"DEEPSEEK_API_KEY": "offline-test"},
                        clear=True,
                    ),
                    patch.object(main_async.dotenv, "load_dotenv"),
                    patch.object(main_async, "DeepSeekChatModel", create_model),
                    patch.object(
                        main_async,
                        "FileStorage",
                        side_effect=lambda _: file_storage(storage_dir),
                    ),
                    patch("builtins.input", side_effect=[question, "quit"]),
                    redirect_stdout(output),
                ):
                    main_async.main()
                outputs.append(output.getvalue())

        self.assertEqual(len(requests), 2)
        self.assertEqual(
            [message["content"] for message in requests[1]["messages"][-3:]],
            ["我叫小林", "你叫小林。", "我叫什么？"],
        )
        self.assertIn("创建新会话：demo", outputs[0])
        self.assertIn("[会话已保存]", outputs[0])
        self.assertIn("已恢复会话：demo，历史消息 2 条", outputs[1])
        self.assertIn("[会话已保存]", outputs[1])
        self.assertTrue(all(client.is_closed for client in clients))
