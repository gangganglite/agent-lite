import json
import unittest

import httpx2
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.model._deepseek._model import DeepSeekChatModel


class TestAgent(unittest.IsolatedAsyncioTestCase):
    async def test_single_turn_reply(self) -> None:
        """验证单轮对话发送的消息顺序，以及最终返回的回复文本。"""
        requests = []

        def mock_deepseek(request: httpx2.Request) -> httpx2.Response:
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json={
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
                },
            )

        transport = httpx2.MockTransport(mock_deepseek)
        async with httpx2.AsyncClient(transport=transport) as client:
            model = DeepSeekChatModel(
                credential=DeepSeekCredential(api_key=SecretStr("offline-test")),
                model="test-model",
                http_client=client,
            )
            agent = Agent(name="助手", system_prompt="只回答城市名。", model=model)
            reply = await agent.reply("法国的首都是哪里？")

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["model"], "test-model")
        self.assertIs(requests[0]["stream"], False)
        self.assertEqual(
            requests[0]["messages"],
            [
                {"role": "system", "content": "只回答城市名。"},
                {"role": "user", "content": "法国的首都是哪里？"},
            ],
        )
        self.assertEqual(reply, "巴黎")
