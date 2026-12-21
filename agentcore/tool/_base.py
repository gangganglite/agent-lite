from abc import ABC, abstractmethod
from typing import Any


class ToolBase(ABC):
    """工具抽象基类。"""

    name: str

    description: str

    input_schema: dict[str, Any]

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