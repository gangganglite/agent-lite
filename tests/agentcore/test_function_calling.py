import json
import unittest
from collections.abc import AsyncIterator
from contextlib import redirect_stdout
from io import StringIO

import httpx2
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.formatter import DeepSeekChatFormatter
from agentcore.message import (
    AssistantMsg,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.tool import FunctionTool, Toolkit
import main_async


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


class DeepSeekStream(httpx2.AsyncByteStream):
    def __init__(self, events: list[dict]) -> None:
        self.events = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            chunk = {
                "id": "chatcmpl-tool-stream",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test-model",
                **event,
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"


class TestToolFormatter(unittest.IsolatedAsyncioTestCase):
    async def test_formats_tool_call_and_result_in_order(self) -> None:
        formatter = DeepSeekChatFormatter()
        result = await formatter.format(
            [
                AssistantMsg(
                    name="助手",
                    content=[
                        ThinkingBlock(thinking="需要计算"),
                        ToolCallBlock(
                            id="call-1",
                            name="add",
                            input='{"a":2,"b":3}',
                        ),
                        ToolResultBlock(
                            id="call-1",
                            name="add",
                            output="5",
                        ),
                    ],
                )
            ]
        )

        self.assertEqual(
            result,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "需要计算",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "add",
                                "arguments": '{"a":2,"b":3}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "name": "add",
                    "content": "5",
                },
            ],
        )


class TestToolRequest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[dict] = []
        self.toolkit = Toolkit()
        await self.toolkit.add_tool(FunctionTool(add))

    def model_for(self, handler) -> DeepSeekChatModel:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        return DeepSeekChatModel(
            credential=DeepSeekCredential(
                api_key=SecretStr("offline-test"),
            ),
            model="test-model",
            http_client=client,
        )

    async def test_agent_sends_tool_schema_and_receives_call(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-tool",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "add",
                                            "arguments": '{"a":2,"b":3}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )

        agent = Agent(
            name="助手",
            system_prompt="需要计算时使用工具。",
            model=self.model_for(handler),
            toolkit=self.toolkit,
        )
        reply = await agent.reply("计算 2 + 3")

        self.assertEqual(
            self.requests[0]["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "计算两个整数的和。",
                        "parameters": FunctionTool(add).input_schema,
                    },
                }
            ],
        )
        calls = reply.get_tool_calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "add")
        self.assertEqual(calls[0].input, '{"a":2,"b":3}')
        self.assertEqual(calls[0].id, "call-1")
        self.assertEqual(len(self.requests), 1)

    async def test_streaming_tool_arguments_are_forwarded(self) -> None:
        arguments = '{"a":2,"b":3}'

        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            events = [
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": None,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call-2",
                                        "type": "function",
                                        "function": {
                                            "name": "add",
                                            "arguments": arguments[:7],
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "type": "function",
                                        "function": {
                                            "arguments": arguments[7:],
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                },
            ]
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DeepSeekStream(events),
            )

        agent = Agent(
            name="助手",
            system_prompt="需要计算时使用工具。",
            model=self.model_for(handler),
            toolkit=self.toolkit,
        )
        chunks = [
            chunk
            async for chunk in agent.reply_stream("计算 2 + 3")
        ]

        self.assertEqual(self.requests[0]["tools"][0]["function"]["name"], "add")
        self.assertTrue(self.requests[0]["stream"])
        self.assertEqual(len(chunks), 2)
        reply = agent.state.context[-1]
        self.assertEqual(
            reply.get_tool_calls(),
            [
                ToolCallBlock(
                    id="call-2",
                    name="add",
                    input=arguments,
                )
            ],
        )

    async def test_async_cli_displays_tool_call(self) -> None:
        arguments = '{"a":2,"b":3}'

        def handler(request: httpx2.Request) -> httpx2.Response:
            events = [
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call-cli",
                                        "type": "function",
                                        "function": {
                                            "name": "add",
                                            "arguments": arguments,
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                }
            ]
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DeepSeekStream(events),
            )

        agent = Agent(
            name="助手",
            system_prompt="需要计算时使用工具。",
            model=self.model_for(handler),
            toolkit=self.toolkit,
        )
        output = StringIO()
        with redirect_stdout(output):
            await main_async.print_stream(agent, "计算 2 + 3")

        self.assertIn(
            "模型请求调用工具 add，参数：{\"a\":2,\"b\":3}",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
