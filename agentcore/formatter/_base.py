from abc import ABC, abstractmethod

from agentcore.message import Msg


class FormatterBase(ABC):
    @abstractmethod
    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, str]]:
        """将框架消息转换为模型 API 接受的格式。"""