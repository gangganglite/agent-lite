import json
import unittest
from collections.abc import AsyncIterator
from contextlib import redirect_stdout
from io import StringIO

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
    ToolResultEndEvent,
    ToolResultStartEvent,
)
from agentcore.formatter import DeepSeekChatFormatter
from agentcore.message import (
    AssistantMsg,
    Msg,
    ThinkingBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
)
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.tool import FunctionTool, Toolkit
from agentcore.types._reply import ReplyFinishedReason


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b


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


def tool_delta(
    call_id: str | None,
    name: str | None,
    arguments: str,
    *,
    finish: bool = True,
) -> dict:
    function = {"arguments": arguments}
    call = {"index": 0, "type": "function", "function": function}
    if call_id is not None:
        call["id"] = call_id
    if name is not None:
        function["name"] = name
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if finish else None,
                "delta": {"tool_calls": [call]},
            }
        ]
    }


def text_event(text: str) -> dict:
    return {
        "choices": [{"index": 0, "finish_reason": "stop", "delta": {"content": text}}]
    }


def usage_event(inputs: int, outputs: int, cached: int) -> dict:
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": inputs,
            "completion_tokens": outputs,
            "total_tokens": inputs + outputs,
            "prompt_cache_hit_tokens": cached,
        },
    }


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
        await self.toolkit.add_tool(FunctionTool(add, is_read_only=True))

    def model_for(self, handler, **kwargs) -> DeepSeekChatModel:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        return DeepSeekChatModel(
            credential=DeepSeekCredential(
                api_key=SecretStr("offline-test"),
            ),
            model="test-model",
            http_client=client,
            **kwargs,
        )

    async def test_compress_mid_reply_and_resume_stream(self) -> None:
        """首次提问后连续取三页数据，第四次推理前压缩掉整条助手消息。"""
        fetched = []

        def fetch(page: int) -> str:
            fetched.append(page)
            return "x" * (4 * [2200, 2100, 2100][page - 1])

        await self.toolkit.add_tool(FunctionTool(fetch, is_read_only=True))
        streams = iter(
            [tool_delta(f"p{i}", "fetch", json.dumps({"page": i})) for i in (1, 2, 3)]
            + [text_event("已完成")]
        )

        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            if body["stream"]:
                return httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=DeepSeekStream([next(streams), usage_event(10, 4, 2)]),
                )
            return httpx2.Response(
                200,
                json={
                    "id": "summary",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "三页已查完，待汇总",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 6500,
                        "completion_tokens": 20,
                        "total_tokens": 6520,
                    },
                },
            )

        agent = Agent(
            "助手", "查询", self.model_for(handler, context_size=8000), self.toolkit
        )
        items = []
        async for item in agent.reply_stream("Q" * 400, yield_final_msg=True):
            items.append(item)
            if isinstance(item, ToolResultStartEvent):
                pending = agent.state.get_unfinished_tool_calls(agent.name)
                self.assertEqual([c.id for c in pending], [item.tool_call_id])
            if isinstance(item, ToolResultEndEvent):
                self.assertEqual(agent.state.get_unfinished_tool_calls(agent.name), [])

        self.assertEqual(fetched, [1, 2, 3])
        self.assertEqual(
            [r["stream"] for r in self.requests], [True, True, True, False, True]
        )
        prompt, resumed = self.requests[-2:]
        self.assertNotIn("tools", prompt)
        self.assertEqual(
            [m["tool_call_id"] for m in prompt["messages"] if m["role"] == "tool"],
            ["p1", "p2", "p3"],
        )
        self.assertIn("tools", resumed)
        self.assertEqual([m["role"] for m in resumed["messages"]], ["system", "user"])
        self.assertIn("三页已查完", resumed["messages"][-1]["content"])
        self.assertEqual(agent.state.cur_iter, 3)
        reply = items[-1]
        self.assertEqual({event.reply_id for event in items[:-1]}, {reply.id})
        self.assertEqual(reply.get_text_content(), "已完成")
        self.assertEqual(agent.state.context, [reply])
        self.assertEqual(
            (reply.usage.input_tokens, reply.usage.output_tokens), (6540, 36)
        )
        self.assertEqual(reply.usage.cache_input_tokens, 8)

    async def test_agent_sends_tool_schema_and_receives_call(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            if len(self.requests) > 1:
                return httpx2.Response(
                    200,
                    json={
                        "id": "chatcmpl-final",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "计算结果是 5。",
                                },
                            }
                        ],
                    },
                )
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
                        "parameters": FunctionTool(add, is_read_only=True).input_schema,
                    },
                }
            ],
        )
        calls = reply.get_tool_calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "add")
        self.assertEqual(calls[0].input, '{"a":2,"b":3}')
        self.assertEqual(calls[0].id, "call-1")
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(reply.get_text_content(), "计算结果是 5。")

    def streaming_agent(self, *responses: list[dict], max_iters: int = 5) -> Agent:
        """每次模型调用消费一组 SSE 数据，保留发给模型的请求供断言。"""

        def handler(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DeepSeekStream(responses[len(self.requests) - 1]),
            )

        return Agent(
            name="助手",
            system_prompt="需要计算时使用工具。",
            model=self.model_for(handler),
            toolkit=self.toolkit,
            max_iters=max_iters,
        )

    async def test_streaming_tool_arguments_are_forwarded(self) -> None:
        arguments = '{"a":2,"b":3}'
        agent = self.streaming_agent(
            [
                tool_delta("call-2", "add", arguments[:7], finish=False),
                tool_delta(None, None, arguments[7:]),
                usage_event(10, 4, 2),
            ],
            [text_event("结果是 5。"), usage_event(20, 6, 3)],
        )
        items = [
            item
            async for item in agent.reply_stream("计算 2 + 3", yield_final_msg=True)
        ]

        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0]["tools"][0]["function"]["name"], "add")
        self.assertTrue(self.requests[0]["stream"])
        self.assertEqual(
            [type(item) for item in items],
            [
                ReplyStartEvent,
                ModelCallStartEvent,
                ModelDeltaEvent,
                ModelDeltaEvent,
                ModelCallEndEvent,
                ToolResultStartEvent,
                ToolResultEndEvent,
                ModelCallStartEvent,
                ModelDeltaEvent,
                ModelCallEndEvent,
                ReplyEndEvent,
                Msg,
            ],
        )
        reply = items[-1]
        self.assertEqual({e.reply_id for e in items[:-1]}, {reply.id})
        self.assertEqual(
            [e.call_no for e in items if isinstance(e, ModelDeltaEvent)], [1, 1, 2]
        )
        self.assertEqual(
            [
                (e.call_no, e.input_tokens, e.output_tokens)
                for e in items
                if isinstance(e, ModelCallEndEvent)
            ],
            [(1, 10, 4), (2, 20, 6)],
        )
        self.assertEqual(items[5], ToolResultStartEvent(reply.id, "call-2", "add"))
        self.assertEqual(items[6], ToolResultEndEvent(reply.id, "call-2", "add", True))
        self.assertEqual(self.requests[1]["messages"][-1]["content"], "5")
        self.assertEqual(
            reply.get_tool_calls(),
            [
                ToolCallBlock(
                    id="call-2",
                    name="add",
                    input=arguments,
                    state=ToolCallState.FINISHED,
                )
            ],
        )
        self.assertEqual(reply.get_text_content(), "结果是 5。")
        self.assertEqual(reply.usage.input_tokens, 30)
        self.assertEqual(reply.usage.output_tokens, 10)
        self.assertEqual(reply.usage.cache_input_tokens, 5)
        self.assertEqual(len(agent.state.context), 2)
        self.assertEqual(agent.state.context[-1], reply)

    async def test_async_cli_displays_tool_call(self) -> None:
        """工具开始与结束按执行顺序显示，最终消息不重复输出正文。"""
        await self.toolkit.add_tool(FunctionTool(multiply, is_read_only=True))
        agent = self.streaming_agent(
            [tool_delta("call-add", "add", '{"a":2,"b":3}'), usage_event(10, 4, 2)],
            [
                tool_delta("call-mul", "multiply", '{"a":5,"b":4}'),
                usage_event(20, 6, 3),
            ],
            [text_event("答案是 20。"), usage_event(30, 5, 0)],
        )
        output = StringIO()
        with redirect_stdout(output):
            await main_async.print_stream(agent, "先算 2+3，再把结果乘以4")

        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "[回复开始] 助手",
                "[模型开始 #1] test-model",
                "[模型结束 #1] completed | 输入 10 | 输出 4",
                "[工具开始] 调用工具 add，正在执行……",
                "[工具结束] add 执行成功",
                "[模型开始 #2] test-model",
                "[模型结束 #2] completed | 输入 20 | 输出 6",
                "[工具开始] 调用工具 multiply，正在执行……",
                "[工具结束] multiply 执行成功",
                "[模型开始 #3] test-model",
                "助手：答案是 20。",
                "[模型结束 #3] completed | 输入 30 | 输出 5",
                "[回复结束] 结束原因：completed",
                "本轮 Token：输入 60（缓存命中 5） | 输出 15 | 合计 75",
            ],
        )
        self.assertEqual(self.requests[2]["messages"][-1]["content"], "20")

    async def test_failed_tool_is_reported_and_model_can_continue(self) -> None:
        agent = self.streaming_agent(
            [tool_delta("bad", "add", "[]")],
            [text_event("请提供两个整数。")],
        )
        output = StringIO()
        with redirect_stdout(output):
            await main_async.print_stream(agent, "计算")

        self.assertIn("[工具结束] add 执行失败", output.getvalue())
        self.assertIn("助手：请提供两个整数。", output.getvalue())
        result = self.requests[1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], "bad")
        self.assertIn("工具执行失败", result["content"])
        self.assertIs(
            agent.state.context[-1].finished_reason, ReplyFinishedReason.COMPLETED
        )

    async def test_streaming_max_iters_skips_pending_call(self) -> None:
        agent = self.streaming_agent(
            [tool_delta("first", "add", '{"a":2,"b":3}')],
            [tool_delta("pending", "add", '{"a":5,"b":4}')],
            max_iters=1,
        )
        items = [
            item async for item in agent.reply_stream("计算", yield_final_msg=True)
        ]
        self.assertEqual(
            [e.tool_call_id for e in items if isinstance(e, ToolResultStartEvent)],
            ["first"],
        )
        notice, end, reply = items[-3:]
        self.assertIsInstance(notice, ModelDeltaEvent)
        self.assertIn("已达到工具调用轮数上限", notice.chunk.get_text_content())
        self.assertEqual(notice.chunk.get_text_content(), reply.get_text_content())
        self.assertEqual(
            end,
            ReplyEndEvent(
                reply.id, ReplyFinishedReason.EXCEED_MAX_ITERS, agent.state.session_id
            ),
        )
        self.assertEqual([call.id for call in reply.get_tool_calls()], ["first"])

    async def test_react_executes_two_function_calls(self) -> None:
        """先调用 add，再调用 multiply，最终把两次结果交给模型。"""
        toolkit = Toolkit()
        await toolkit.add_tool(FunctionTool(add, is_read_only=True))
        await toolkit.add_tool(FunctionTool(multiply, is_read_only=True))

        tool_calls = [
            ("call-add", "add", '{"a":2,"b":3}'),
            ("call-multiply", "multiply", '{"a":5,"b":4}'),
        ]

        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            if len(self.requests) <= 2:
                call_id, name, arguments = tool_calls[len(self.requests) - 1]
                return httpx2.Response(
                    200,
                    json={
                        "id": f"chatcmpl-{call_id}",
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
                                            "id": call_id,
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": arguments,
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )

            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-final",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "计算结果是 20。",
                            },
                        }
                    ],
                },
            )

        agent = Agent(
            name="助手",
            system_prompt="使用工具计算。",
            model=self.model_for(handler),
            toolkit=toolkit,
            max_iters=3,
        )
        reply = await agent.reply("先算 2+3，再把结果乘以4")

        self.assertEqual(len(self.requests), 3)
        self.assertEqual(
            [call.name for call in reply.get_tool_calls()],
            ["add", "multiply"],
        )
        results = [
            block for block in reply.content if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(
            [(block.id, block.output) for block in results],
            [("call-add", "5"), ("call-multiply", "20")],
        )
        self.assertEqual(reply.get_text_content(), "计算结果是 20。")
        second_request_messages = self.requests[1]["messages"]
        tool_messages = [
            message for message in second_request_messages if message["role"] == "tool"
        ]
        self.assertEqual(
            [
                (message["tool_call_id"], message["content"])
                for message in tool_messages
            ],
            [("call-add", "5")],
        )
        third_request_messages = self.requests[2]["messages"]
        self.assertEqual(
            [
                message["tool_call_id"]
                for message in third_request_messages
                if message["role"] == "tool"
            ],
            ["call-add", "call-multiply"],
        )

    async def test_react_stops_at_max_iters(self) -> None:
        toolkit = Toolkit()
        await toolkit.add_tool(FunctionTool(add, is_read_only=True))

        def handler(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(json.loads(request.content))
            call_number = len(self.requests)
            return httpx2.Response(
                200,
                json={
                    "id": f"chatcmpl-limit-{call_number}",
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
                                        "id": f"call-{call_number}",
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
            system_prompt="使用工具计算。",
            model=self.model_for(handler),
            toolkit=toolkit,
            max_iters=1,
        )
        reply = await agent.reply("计算")

        self.assertEqual(len(self.requests), 2)
        self.assertEqual(
            [
                (block.id, block.output)
                for block in reply.content
                if isinstance(block, ToolResultBlock)
            ],
            [("call-1", "5")],
        )
        self.assertEqual(
            [block.id for block in reply.get_tool_calls()],
            ["call-1"],
        )
        self.assertIs(
            reply.finished_reason,
            ReplyFinishedReason.EXCEED_MAX_ITERS,
        )
        self.assertEqual(
            reply.get_text_content(),
            "已达到工具调用轮数上限（1），本轮结束。",
        )


if __name__ == "__main__":
    unittest.main()
