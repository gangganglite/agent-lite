import asyncio
import json
from typing import Any

from agentcore.message import TextBlock, ToolCallBlock, ToolResultState
from agentcore.state import AgentState
from agentcore.tool._base import ToolBase
from agentcore.tool._response import ToolResponse


class Toolkit:
    '''
    tool的管理工具，负责工具给llm的传入、调用
    '''

    def __init__(self):
        self._tools: dict[str, ToolBase] = {}
        self._groups: dict[str, set[str]] = {"basic": set()}

    async def add_tool(self, tool: ToolBase, *, group: str = "basic") -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具已存在: {tool.name}")
        if not group:
            raise ValueError("工具分组不能为空")

        self._tools[tool.name] = tool
        self._groups.setdefault(group, set()).add(tool.name)

    async def get_tool(
            self,
            name: str,
    ) -> ToolBase | None:
        return self._tools.get(name)

    async def remove_tool(self, name: str) -> ToolBase | None:
        """移除工具并从其分组中删除。"""
        tool = self._tools.pop(name, None)
        if tool is not None:
            for names in self._groups.values():
                names.discard(name)
        return tool

    async def get_tool_schemas(
        self,
        groups: list[str] | None = None,
        *,
        include_internal: bool = False,
    ) -> list[dict]:
        names = set(self._tools)
        if groups is not None:
            names = {
                name
                for group in groups
                for name in self._groups.get(group, set())
            }
        return [
            tool.get_tool_schema()
            for tool in self._tools.values()
            if tool.name in names
            and (include_internal or not tool.is_internal)
        ]

    async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
    ) -> Any:

        tool = await self.get_tool(name)

        if tool is None:
            raise ValueError(f"工具不存在: {name}")

        return await tool.call(**arguments)

    async def call_tool_stream(
        self,
        tool_call: ToolCallBlock,
        *,
        state: AgentState | None = None,
    ):
        """以 AgentScope 风格返回工具增量结果和最终结果。"""
        tool = await self.get_tool(tool_call.name)
        if tool is None:
            yield ToolResponse(
                content=[TextBlock(text=f"工具不存在：{tool_call.name}")],
                state=ToolResultState.ERROR,
                id=tool_call.id,
            )
            return

        try:
            arguments = json.loads(tool_call.input)
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须是 JSON 对象")

            if tool.is_state_injected:
                if state is None:
                    raise ValueError("该工具需要 AgentState")
                arguments["_agent_state"] = state

            response = ToolResponse(id=tool_call.id)

            async def execute():
                async for chunk in tool(**arguments):
                    response.append_chunk(chunk)
                    yield chunk

            if tool.timeout is None:
                async for chunk in execute():
                    yield chunk
            else:
                async with asyncio.timeout(tool.timeout):
                    async for chunk in execute():
                        yield chunk

            if response.state == ToolResultState.RUNNING:
                response.state = ToolResultState.SUCCESS
            yield response
        except TimeoutError:
            yield ToolResponse(
                content=[TextBlock(text=f"工具执行超时：{tool.name}")],
                state=ToolResultState.ERROR,
                id=tool_call.id,
            )
        except Exception as error:  # noqa: BLE001 - 工具错误统一转为结果
            yield ToolResponse(
                content=[
                    TextBlock(text=f"工具执行失败（{type(error).__name__}）")
                ],
                state=ToolResultState.ERROR,
                id=tool_call.id,
            )

    async def call_tools(
        self,
        tool_calls: list[ToolCallBlock],
        *,
        state: AgentState | None = None,
    ) -> list[ToolResponse]:
        """执行一批工具调用，并按输入顺序返回完整结果。

        标记为并发安全的工具会并发执行，其他工具按顺序执行。
        该方法暂时只负责工具层，Agent 的权限确认仍保持串行。
        """

        async def execute(call: ToolCallBlock) -> ToolResponse:
            response = None
            async for item in self.call_tool_stream(call, state=state):
                if isinstance(item, ToolResponse):
                    response = item
            if response is None:
                return ToolResponse(
                    content=[TextBlock(text="工具没有返回完整结果")],
                    state=ToolResultState.ERROR,
                    id=call.id,
                )
            return response

        safe: list[tuple[int, ToolCallBlock]] = []
        unsafe: list[tuple[int, ToolCallBlock]] = []
        for index, call in enumerate(tool_calls):
            tool = await self.get_tool(call.name)
            if tool is not None and tool.is_concurrency_safe:
                safe.append((index, call))
            else:
                unsafe.append((index, call))

        results: list[ToolResponse | None] = [None] * len(tool_calls)
        if safe:
            safe_results = await asyncio.gather(
                *(execute(call) for _, call in safe)
            )
            for (index, _), result in zip(safe, safe_results, strict=True):
                results[index] = result
        for index, call in unsafe:
            results[index] = await execute(call)

        return [result for result in results if result is not None]
