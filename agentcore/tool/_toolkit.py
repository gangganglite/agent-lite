from typing import Any

from agentcore.tool._base import ToolBase


class Toolkit:
    '''
    tool的管理工具，负责工具给llm的传入、调用
    '''

    def __init__(self):
        self._tools: dict[str, ToolBase] = {}

    async def add_tool(self, tool: ToolBase) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具已存在: {tool.name}")

        self._tools[tool.name] = tool

    async def get_tool(
            self,
            name: str,
    ) -> ToolBase | None:
        return self._tools.get(name)

    async def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }
            for tool in self._tools.values()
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