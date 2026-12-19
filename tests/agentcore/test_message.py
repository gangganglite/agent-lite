import unittest

from pydantic import ValidationError

from agentcore.message import AssistantMsg, Msg, SystemMsg, TextBlock, UserMsg


class TestMessage(unittest.TestCase):
    def test_message_factories(self) -> None:
        """三种工厂函数都应保留发送者，并将字符串包装为文本块。"""
        for factory, role in (
            (SystemMsg, "system"),
            (UserMsg, "user"),
            (AssistantMsg, "assistant"),
        ):
            with self.subTest(role=role):
                msg = factory(name="小林", content="你好")
                self.assertIsInstance(msg, Msg)
                self.assertEqual(msg.name, "小林")
                self.assertEqual(msg.role, role)
                self.assertEqual(len(msg.content), 1)
                self.assertIsInstance(msg.content[0], TextBlock)
                self.assertEqual(msg.content[0].text, "你好")
                self.assertEqual(msg.get_text_content(), "你好")

    def test_join_text_blocks(self) -> None:
        """按原顺序拼接独立文本块，默认换行，也支持指定分隔符。"""
        blocks = [TextBlock(text="第一段"), TextBlock(text="第二段")]
        msg = UserMsg(name="小林", content=blocks)

        self.assertEqual(msg.get_text_content(), "第一段\n第二段")
        self.assertEqual(msg.get_text_content(separator=" | "), "第一段 | 第二段")
        self.assertEqual(msg.get_text_content(separator=""), "第一段第二段")

    def test_empty_content(self) -> None:
        """空列表和空字符串提取出的文本都为空，但保留不同的消息结构。"""
        empty = UserMsg(name="小林", content=[])
        blank = UserMsg(name="小林", content="")
        self.assertEqual(empty.content, [])
        self.assertEqual(len(blank.content), 1)
        self.assertEqual(empty.get_text_content(), "")
        self.assertEqual(blank.get_text_content(), "")

    def test_message_and_block_ids(self) -> None:
        """内容相同的两次消息也应生成各自的消息 ID 和文本块 ID。"""
        first = UserMsg(name="小林", content="你好")
        second = UserMsg(name="小林", content="你好")
        self.assertNotEqual(first.id, second.id)
        self.assertNotEqual(first.content[0].id, second.content[0].id)

    def test_invalid_role(self) -> None:
        """拒绝未定义的角色。"""
        with self.assertRaises(ValidationError):
            Msg(name="小林", role="unknown", content=[TextBlock(text="你好")])
