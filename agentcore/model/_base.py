from abc import ABC, abstractmethod

from agentcore.message import Msg
from agentcore.model._model_response import ChatResponse


class ChatModelBase(ABC):
    def __init__(self, model: str) -> None:
        self.model = model

    async def __call__(self, messages: list[Msg]) -> ChatResponse:
        """模型共用的调用入口。"""
        return await self._call_api(model_name=self.model, messages=messages)

    @abstractmethod
    async def _call_api(self, model_name: str, messages: list[Msg]) -> ChatResponse:
        """由子类发送请求并提取回复文本。"""
