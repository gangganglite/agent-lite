import json
import unittest

from pydantic import BaseModel

from agentcore.agent import Agent
from agentcore.exception import StructuredOutputError
from agentcore.message import TextBlock, ToolCallBlock, ToolResultBlock, UserMsg
from agentcore.model import ChatResponse
from tests.agentcore.test_compress_context import ScriptModel


class UserInfo(BaseModel):
    name: str
    age: int


def structured_call(call_id: str, payload: dict) -> ChatResponse:
    return ChatResponse(
        content=[
            ToolCallBlock(
                id=call_id,
                name="GenerateStructuredOutput",
                input=json.dumps(payload, ensure_ascii=False),
            )
        ],
        is_last=True,
    )


class TestStructuredOutput(unittest.IsolatedAsyncioTestCase):
    async def test_model_structured_output_api(self) -> None:
        model = ScriptModel(structured_call("s1", {"name": "小林", "age": 20}))

        result = await model.generate_structured_output(
            [UserMsg("user", "提取用户信息")],
            UserInfo,
        )

        self.assertEqual(result.content, {"name": "小林", "age": 20})

    async def test_valid_structured_output_is_attached_to_msg(self) -> None:
        agent = Agent(
            "助手",
            "请返回结构化结果",
            ScriptModel(structured_call("s1", {"name": "小林", "age": 20})),
        )

        reply = await agent.reply(
            "我叫小林，今年 20 岁",
            structured_schema=UserInfo,
        )

        self.assertEqual(
            reply.structured_output,
            {"name": "小林", "age": 20},
        )
        self.assertEqual(agent.state.reply_context.structured_output, reply.structured_output)
        self.assertTrue(
            any(isinstance(block, ToolResultBlock) for block in reply.content)
        )
        self.assertEqual(reply.get_text_content(), "结构化输出生成成功。")

    async def test_validation_error_is_sent_back_for_retry(self) -> None:
        model = ScriptModel(
            structured_call("s1", {"name": "小林"}),
            structured_call("s2", {"name": "小林", "age": 20}),
        )
        agent = Agent("助手", "请返回结构化结果", model)

        reply = await agent.reply("提取用户信息", structured_schema=UserInfo)

        self.assertEqual(reply.structured_output, {"name": "小林", "age": 20})
        self.assertEqual(len(model.calls), 2)
        results = [block for block in reply.content if isinstance(block, ToolResultBlock)]
        self.assertEqual(len(results), 2)
        self.assertIn("校验失败", results[0].output)
        self.assertIn("生成成功", results[1].output)

    async def test_plain_text_exceeding_attempts_raises(self) -> None:
        model = ScriptModel(
            ChatResponse(content=[TextBlock(text="普通文本")], is_last=True),
            ChatResponse(content=[TextBlock(text="仍然是普通文本")], is_last=True),
        )
        agent = Agent(
            "助手",
            "请返回结构化结果",
            model,
            structured_output_max_attempts=2,
        )

        with self.assertRaises(StructuredOutputError):
            await agent.reply("提取信息", structured_schema=UserInfo)

        self.assertEqual(len(model.calls), 2)

    async def test_invalid_tool_output_exceeding_attempts_raises(self) -> None:
        model = ScriptModel(
            structured_call("s1", {"name": "小林"}),
            structured_call("s2", {"name": "小林"}),
        )
        agent = Agent(
            "助手",
            "请返回结构化结果",
            model,
            structured_output_max_attempts=2,
        )

        with self.assertRaises(StructuredOutputError):
            await agent.reply("提取信息", structured_schema=UserInfo)

        self.assertEqual(len(model.calls), 2)
