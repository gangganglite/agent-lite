import json
import unittest

import httpx2
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.formatter import FormatterBase
from agentcore.message import AssistantMsg, Msg, TextBlock, UserMsg
from agentcore.message._base import MessageUsage
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.model._model_usage import ChatUsage
from agentcore.types import ReplyFinishedReason


class TestAgent(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests = []
        self.response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "巴黎"},
                    "finish_reason": "stop",
                }
            ],
        }

        def mock_deepseek(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(json.loads(request.content))
            return httpx2.Response(200, json=self.response)

        self.client = httpx2.AsyncClient(transport=httpx2.MockTransport(mock_deepseek))
        self.addAsyncCleanup(self.client.aclose)
        self.agent = Agent(
            name="助手", system_prompt="只回答城市名。", model=self._make_model()
        )

    def _make_model(self, formatter: FormatterBase | None = None) -> DeepSeekChatModel:
        return DeepSeekChatModel(
            credential=DeepSeekCredential(api_key=SecretStr("offline-test")),
            model="test-model",
            formatter=formatter,
            http_client=self.client,
        )

    async def test_single_turn_reply(self) -> None:
        """没有用量信息时，仍能返回完整的助手消息。"""
        reply = await self.agent.reply("法国的首都是哪里？")

        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(request["model"], "test-model")
        self.assertIs(request["stream"], False)
        self.assertEqual(
            request["messages"],
            [
                {"role": "system", "content": "只回答城市名。"},
                {"role": "user", "content": "法国的首都是哪里？"},
            ],
        )
        self.assertIsInstance(reply, Msg)
        self.assertEqual(reply.role, "assistant")
        self.assertEqual(reply.name, "助手")
        self.assertEqual(reply.id, self.agent.state.context[-1].id)
        self.assertIsNotNone(reply.finished_at)
        self.assertEqual(reply.get_text_content(), "巴黎")
        self.assertIs(reply.finished_reason, ReplyFinishedReason.COMPLETED)
        self.assertIsNone(reply.usage)

    async def test_reply_accepts_user_msg(self) -> None:
        user_msg = UserMsg(name="小林", content="法国的首都是哪里？")

        reply = await self.agent.reply(user_msg)

        self.assertEqual(reply.get_text_content(), "巴黎")
        self.assertEqual(self.agent.state.context[0], user_msg)
        self.assertEqual(
            self.requests[0]["messages"],
            [
                {"role": "system", "content": "只回答城市名。"},
                {"role": "user", "content": "法国的首都是哪里？"},
            ],
        )

    async def test_reply_accepts_list_of_messages_in_order(self) -> None:
        inputs = [
            UserMsg(name="小林", content="请记住这个城市。"),
            UserMsg(name="小林", content="法国的首都是哪里？"),
        ]

        reply = await self.agent.reply(inputs)

        self.assertEqual(reply.get_text_content(), "巴黎")
        self.assertEqual(self.agent.state.context[:2], inputs)
        self.assertEqual(
            self.requests[0]["messages"],
            [
                {"role": "system", "content": "只回答城市名。"},
                {"role": "user", "content": "请记住这个城市。"},
                {"role": "user", "content": "法国的首都是哪里？"},
            ],
        )

    async def test_reply_rejects_empty_or_invalid_message_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "不能为空"):
            await self.agent.reply([])
        with self.assertRaisesRegex(TypeError, "必须是 Msg"):
            await self.agent.reply(["not a message"])
        self.assertEqual(self.agent.state.context, [])

    async def test_model_formats_message_blocks(self) -> None:
        """模型将多个文本块按顺序合并，助手消息保留推理字段。"""
        messages = [
            AssistantMsg(name="助手", content="请问哪个国家？"),
            UserMsg(
                name="小林", content=[TextBlock(text="法国"), TextBlock(text="首都")]
            ),
        ]
        await self.agent.model(messages=messages)

        self.assertEqual(
            self.requests[0]["messages"],
            [
                {
                    "role": "assistant",
                    "content": "请问哪个国家？",
                    "reasoning_content": "",
                },
                {"role": "user", "content": "法国\n首都"},
            ],
        )

    async def test_model_uses_custom_formatter(self) -> None:
        """检查 SDK 实际发送的消息是否来自传入的 Formatter。"""

        class PrefixFormatter(FormatterBase):
            async def format(self, msgs: list[Msg]) -> list[dict[str, str]]:
                return [
                    {
                        "role": msg.role,
                        "content": f"{msg.name}：{msg.get_text_content()}",
                    }
                    for msg in msgs
                ]

        model = self._make_model(formatter=PrefixFormatter())
        await model(messages=[UserMsg(name="小林", content="法国的首都是哪里？")])

        self.assertEqual(len(self.requests), 1)
        self.assertEqual(
            self.requests[0]["messages"],
            [{"role": "user", "content": "小林：法国的首都是哪里？"}],
        )

    async def test_reply_with_usage(self) -> None:
        """模型保留单次调用耗时，助手消息记录本轮 Token 用量。"""
        self.response["usage"] = {
            "prompt_tokens": 20,
            "completion_tokens": 2,
            "total_tokens": 22,
            "prompt_cache_hit_tokens": 8,
        }

        response = await self.agent.model(
            messages=[UserMsg("小林", "法国的首都是哪里？")]
        )
        self.assertIsInstance(response, ChatResponse)
        self.assertEqual(response.id, "chatcmpl-test")
        self.assertTrue(response.is_last)
        self.assertIsInstance(response.usage, ChatUsage)
        self.assertGreaterEqual(response.usage.time, 0)

        reply = await self.agent.reply("法国的首都是哪里？")
        self.assertEqual(reply.get_text_content(), "巴黎")
        self.assertIsInstance(reply.usage, MessageUsage)
        self.assertEqual(reply.usage.input_tokens, 20)
        self.assertEqual(reply.usage.output_tokens, 2)
        self.assertEqual(reply.usage.cache_input_tokens, 8)

    async def test_finish_reasons(self) -> None:
        """内容过滤由模型层标记，有可用文本时 Agent 仍能完成回复。"""
        for reason, model_reason, reply_reason in (
            ("length", FinishedReason.LENGTH, ReplyFinishedReason.LENGTH),
            (
                "content_filter",
                FinishedReason.CONTENT_FILTER,
                ReplyFinishedReason.COMPLETED,
            ),
            ("sensitive", FinishedReason.CONTENT_FILTER, ReplyFinishedReason.COMPLETED),
        ):
            with self.subTest(reason=reason):
                self.response["choices"][0]["finish_reason"] = reason
                response = await self.agent.model(
                    messages=[UserMsg("小林", "法国首都？")]
                )
                self.assertIs(response.finished_reason, model_reason)
                reply = await self.agent.reply("法国的首都是哪里？")
                self.assertIs(reply.finished_reason, reply_reason)
                self.assertEqual(reply.get_text_content(), "巴黎")

    async def test_reply_without_text(self) -> None:
        """候选列表为空或回复没有文本时，明确报告错误。"""
        empty_choice = {
            "index": 0,
            "message": {"role": "assistant", "content": None},
            "finish_reason": "stop",
        }
        for choices, error in (
            ([], "DeepSeek 没有返回回复"),
            ([empty_choice], "模型没有返回有效的回复内容"),
        ):
            with self.subTest(choices=choices):
                self.response["choices"] = choices
                with self.assertRaisesRegex(ValueError, error):
                    await self.agent.reply("法国的首都是哪里？")
                self.assertEqual(self.agent.state.context, [])
