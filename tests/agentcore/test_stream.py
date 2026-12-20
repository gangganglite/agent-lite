import json
import os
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
from agentcore.message import UserMsg
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.model._model_response import FinishedReason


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
        self.agent = Agent(name="助手", system_prompt="请用中文回答。", model=self.model)

    async def test_incremental_output_and_final_response(self) -> None:
        """首段应立即可读，最后只生成一次完整回复，所有片段共用服务端 ID。"""
        stream = self.model.stream([UserMsg(name="小林", content="打个招呼")])
        first = await anext(stream)
        self.assertEqual(self.stream.sent, 1)
        self.assertEqual(first.content, "你")
        chunks = [first] + [chunk async for chunk in stream]

        self.assertEqual(len(self.requests), 1)
        self.assertIs(self.requests[0]["stream"], True)
        self.assertIs(self.requests[0]["stream_options"]["include_usage"], True)
        self.assertEqual(
            [(chunk.content, chunk.is_last) for chunk in chunks],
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
        self.assertEqual([c.content for c in chunks], ["你", "好", "你好"])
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
                self.assertEqual([c.content for c in chunks], ["你", "好", "你好"])
                self.assertIs(chunks[-1].finished_reason, expected)

    async def test_context_saved_once_and_reused(self) -> None:
        """生成过程中不写历史，下一轮只携带一份完整问答。"""
        stream = self.agent.reply_stream("打个招呼")
        first = await anext(stream)
        self.assertEqual(self.agent.state.context, [])
        chunks = [first] + [chunk async for chunk in stream]
        self.assertEqual([c.content for c in chunks], ["你", "好"])
        self.assertTrue(all(not c.is_last for c in chunks))
        self.assertEqual(len(self.agent.state.context), 2)

        self.events = [delta("再见", "stop")]
        reply = [c.content async for c in self.agent.reply_stream("告个别")]
        self.assertEqual(reply, ["再见"])
        self.assertEqual(
            self.requests[1]["messages"],
            [
                {"role": "system", "content": "请用中文回答。"},
                {"role": "user", "content": "打个招呼"},
                {"role": "assistant", "content": "你好"},
                {"role": "user", "content": "告个别"},
            ],
        )
        self.assertEqual(len(self.agent.state.context), 4)
        self.assertEqual(self.agent.state.context[-1].get_text_content(), "再见")

    async def test_interrupted_reply_keeps_previous_turn(self) -> None:
        """缺少 finish_reason 时，即使收到部分文本也不保存本轮消息。"""
        previous = [c.content async for c in self.agent.reply_stream("打个招呼")]
        self.assertEqual(previous, ["你", "好"])
        self.events = [delta("半句")]
        stream = self.agent.reply_stream("再说一句")
        self.assertEqual((await anext(stream)).content, "半句")
        with self.assertRaises(EOFError):
            await anext(stream)
        self.assertEqual(
            [msg.get_text_content() for msg in self.agent.state.context],
            ["打个招呼", "你好"],
        )

    async def test_empty_reply_is_not_saved(self) -> None:
        self.events = [delta(), delta("", "stop")]
        with self.assertRaises(ValueError):
            await anext(self.agent.reply_stream("打个招呼"))
        self.assertEqual(self.agent.state.context, [])

    async def test_cli_prints_reply_once(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            await main_async.print_stream(self.agent, "打个招呼")
        self.assertEqual(output.getvalue(), "助手：你好\n")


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

        output = StringIO()
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline-test"}, clear=True),
            patch.object(main_async.dotenv, "load_dotenv"),
            patch.object(main_async, "DeepSeekChatModel", create_model),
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
        self.assertTrue(output.getvalue().endswith("助手：你好\n"))
