from abc import ABC, abstractmethod
from typing import AsyncIterator

from agentcore._utils._common import _generate_id
from agentcore.message import Msg
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.model.utils import _StreamAccumulator


class ChatModelBase(ABC):
    def __init__(self, model: str) -> None:
        self.model = model

    async def __call__(self, messages: list[Msg]) -> ChatResponse:
        """模型共用的调用入口。"""
        return await self._call_api(model_name=self.model, messages=messages)

    @abstractmethod
    async def _call_api(self, model_name: str, messages: list[Msg]) -> ChatResponse:
        """由子类发送请求并提取回复文本。"""

    async def stream(
        self,
        messages: list[Msg],
    ) -> AsyncIterator[ChatResponse]:

        acc_res = _StreamAccumulator()
        usage = None
        response_id = _generate_id()
        finished_reason = FinishedReason.COMPLETED

        async for chunk in self._stream_api(
                model_name=self.model,
                messages=messages,
        ):
            # 先累计，再返回chunk,因为有些没有内容的块，可能有其他的信息
            acc_res.append_chat_response(chunk)
            acc_res.id = chunk.id

            if not chunk.content:
                continue

            yield chunk

        yield acc_res.build()

    @abstractmethod
    def _stream_api(
        self,
        model_name: str,
        messages: list[Msg],
    ) -> AsyncIterator[ChatResponse]:
        """由具体模型实现流式调用。"""
