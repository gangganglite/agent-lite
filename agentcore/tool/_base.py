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