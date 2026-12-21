import unittest
from copy import deepcopy

from agentcore.formatter import DeepSeekChatFormatter
from agentcore.message import AssistantMsg, SystemMsg, TextBlock, UserMsg


class TestDeepSeekChatFormatter(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.formatter = DeepSeekChatFormatter()

    async def test_roles_order_and_fields(self) -> None:
        """保持消息顺序，只向模型发送角色和文本。"""
        messages = [
            SystemMsg(name="系统", content="只回答城市名。"),
            UserMsg(name="小林", content="法国的首都是哪里？"),
            AssistantMsg(name="助手", content="巴黎"),
        ]

        result = await self.formatter.format(messages)

        self.assertEqual(
            result,
            [
                {"role": "system", "content": "只回答城市名。"},
                {"role": "user", "content": "法国的首都是哪里？"},
                {
                    "role": "assistant",
                    "content": "巴黎",
                    "reasoning_content": "",
                },
            ],
        )

    async def test_continued_and_independent_text(self) -> None:
        """续写内容直接拼接，下一段独立文本仍然换行。"""
        blocks = [
            TextBlock(text="我是一名"),
            TextBlock(text="程序员", continues_text=True),
            TextBlock(text="我喜欢 Python。"),
        ]
        result = await self.formatter.format([UserMsg(name="小林", content=blocks)])

        self.assertEqual(result[0]["content"], "我是一名程序员\n我喜欢 Python。")

    async def test_empty_message_list(self) -> None:
        self.assertEqual(await self.formatter.format([]), [])

    async def test_empty_content_is_skipped(self) -> None:
        """没有内容的消息不应转换成空的 API 消息。"""
        msg = UserMsg(name="小林", content=[])
        self.assertEqual(await self.formatter.format([msg]), [])

    async def test_does_not_modify_messages(self) -> None:
        """格式化不能修改原始消息列表或其中的文本块。"""
        blocks = [TextBlock(text="巴"), TextBlock(text="黎", continues_text=True)]
        messages = [AssistantMsg(name="助手", content=blocks)]
        original = deepcopy(messages)

        await self.formatter.format(messages)

        self.assertEqual(messages, original)
