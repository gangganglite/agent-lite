from abc import ABC, abstractmethod
from typing import AsyncIterator

from agentcore._utils._common import _generate_id
from agentcore.message import Msg
from agentcore.model._model_response import ChatResponse, FinishedReason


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

        content_parts = []
        usage = None
        response_id = _generate_id()
        finished_reason = FinishedReason.COMPLETED

        async for chunk in self._stream_api(
                model_name=self.model,
                messages=messages,
        ):
            response_id = chunk.id

            if chunk.usage is not None:
                usage = chunk.usage

            if chunk.finished_reason != FinishedReason.COMPLETED:
                finished_reason = chunk.finished_reason

            if chunk.content:
                content_parts.append(chunk.content)
                yield chunk

        if not content_parts:
            raise ValueError("模型没有返回回复文本")

        yield ChatResponse(
            id=response_id,
            content="".join(content_parts),
            is_last=True,
            usage=usage,
            finished_reason=finished_reason,
        )

    @abstractmethod
    def _stream_api(
        self,
        model_name: str,
        messages: list[Msg],
    ) -> AsyncIterator[ChatResponse]:
        """由具体模型实现流式调用。"""
