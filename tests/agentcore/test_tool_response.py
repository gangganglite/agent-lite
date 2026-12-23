import asyncio
import unittest
from collections.abc import AsyncIterator

from pydantic import BaseModel

from agentcore.message import TextBlock, ToolCallBlock, ToolResultState
from agentcore.tool import (
    FunctionTool,
    ToolChunk,
    ToolMiddlewareBase,
    ToolResponse,
    Toolkit,
)


class AddInput(BaseModel):
    left: int
    right: int


class TestToolResponse(unittest.IsolatedAsyncioTestCase):
    async def test_append_chunks_and_preserve_failure(self) -> None:
        response = ToolResponse()
        response.append_chunk(
            ToolChunk(content=[TextBlock(text="a")], is_last=False)
        )
        response.append_chunk(
            ToolChunk(
                content=[TextBlock(text="b")],
                state=ToolResultState.ERROR,
                is_last=True,
                metadata={"source": "test"},
            )
        )

        self.assertEqual(response.get_text_content(), "ab")
        self.assertEqual(response.state, ToolResultState.ERROR)
        self.assertEqual(response.metadata["source"], "test")

    async def test_custom_input_schema(self) -> None:
        tool = FunctionTool(
            lambda left, right: left + right,
            input_schema=AddInput,
            is_read_only=True,
        )
        result = await tool.call(left=2, right=3)
        self.assertEqual(result, 5)
        self.assertEqual(
            set(tool.input_schema["properties"]),
            {"left", "right"},
        )

    async def test_async_generator_is_normalized(self) -> None:
        async def stream(value: str) -> AsyncIterator[ToolChunk]:
            yield ToolChunk(content=[TextBlock(text=value[:1])])
            yield ToolChunk(
                content=[TextBlock(text=value[1:])],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )

        toolkit = Toolkit()
        await toolkit.add_tool(FunctionTool(stream, is_read_only=True))
        items = [
            item
            async for item in toolkit.call_tool_stream(
                ToolCallBlock(id="c1", name="stream", input='{"value":"abc"}')
            )
        ]

        self.assertEqual(
            [
                "".join(block.text for block in item.content)
                for item in items
                if isinstance(item, ToolChunk)
            ],
            ["a", "bc"],
        )
        self.assertEqual(items[-1].get_text_content(), "abc")

    async def test_timeout_returns_error_response(self) -> None:
        async def slow() -> str:
            await asyncio.sleep(0.05)
            return "done"

        toolkit = Toolkit()
        await toolkit.add_tool(
            FunctionTool(slow, is_read_only=True, timeout=0.001)
        )
        items = [
            item
            async for item in toolkit.call_tool_stream(
                ToolCallBlock(id="c1", name="slow", input="{}")
            )
        ]

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].state, ToolResultState.ERROR)
        self.assertIn("超时", items[0].get_text_content())

    async def test_groups_filter_schemas(self) -> None:
        toolkit = Toolkit()
        await toolkit.add_tool(
            FunctionTool(lambda: "a", name="query_tool", is_read_only=True),
            group="query",
        )
        await toolkit.add_tool(
            FunctionTool(lambda: "b", name="write_tool", is_read_only=True),
            group="write",
        )

        schemas = await toolkit.get_tool_schemas(groups=["query"])
        self.assertEqual(
            [item["function"]["name"] for item in schemas],
            ["query_tool"],
        )

    async def test_tool_middleware_wraps_execution(self) -> None:
        records = []

        class Recorder(ToolMiddlewareBase):
            async def on_tool_call(
                self,
                tool,
                input_kwargs,
                next_handler,
            ):
                records.append(("before", input_kwargs.copy()))
                async for chunk in next_handler(**input_kwargs):
                    yield chunk
                records.append(("after", tool.name))

        toolkit = Toolkit()
        await toolkit.add_tool(
            FunctionTool(
                lambda value: value + 1,
                name="increment",
                is_read_only=True,
                middlewares=[Recorder()],
            )
        )
        items = [
            item
            async for item in toolkit.call_tool_stream(
                ToolCallBlock(id="c1", name="increment", input='{"value": 4}')
            )
        ]

        self.assertEqual(
            records,
            [("before", {"value": 4}), ("after", "increment")],
        )
        self.assertEqual(items[-1].get_text_content(), "5")

    async def test_call_tools_preserves_input_order(self) -> None:
        async def delayed(value: int) -> int:
            await asyncio.sleep(0.01 if value == 1 else 0)
            return value

        toolkit = Toolkit()
        await toolkit.add_tool(
            FunctionTool(delayed, name="delayed", is_read_only=True)
        )
        results = await toolkit.call_tools(
            [
                ToolCallBlock(id="first", name="delayed", input='{"value":1}'),
                ToolCallBlock(id="second", name="delayed", input='{"value":2}'),
            ]
        )

        self.assertEqual([item.get_text_content() for item in results], ["1", "2"])
