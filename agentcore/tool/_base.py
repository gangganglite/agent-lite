from abc import ABC, abstractmethod
from typing import Any

from agentcore.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)


class ToolBase(ABC):
    """工具抽象基类。"""

    name: str

    description: str

    input_schema: dict[str, Any]

    is_read_only: bool = False

    async def check_read_only(self, tool_input: dict[str, Any]) -> bool:
        """Return whether this particular invocation is read-only."""
        return self.is_read_only

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Return the tool's own permission decision.

        Custom tools require confirmation by default.  A tool can override
        this method when it has input-sensitive permission rules.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="此工具需要人工确认",
        )

    @abstractmethod
    async def call(
        self,
        **kwargs: Any,
    ) -> Any:
        """执行工具。"""

    def get_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }
