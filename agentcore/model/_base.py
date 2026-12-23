import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from agentcore.message import (
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from agentcore.model._model_response import ChatResponse
from agentcore.model.utils import _StreamAccumulator


class ChatModelBase(ABC):
    def __init__(self, model: str, *, context_size: int = 32768) -> None:
        if context_size <= 0:
            raise ValueError("context_size 必须为正数")
        self.model = model
        self.context_size = context_size

    async def count_tokens(
        self,
        messages: list[Msg],
        tools: list[dict] | None = None,
    ) -> int:
        """按 UTF-8 字节数估算请求大小，不代表模型的计费用量。"""
        parts: list[str] = []
        for msg in messages:
            for block in msg.content:
                if isinstance(block, TextBlock):
                    parts.append(block.text)
                elif isinstance(block, ThinkingBlock):
                    parts.append(block.thinking)
                elif isinstance(block, ToolCallBlock):
                    parts.append(block.input)
                elif isinstance(block, ToolResultBlock):
                    parts.append(block.output)
        if tools:
            parts.append(json.dumps(tools, ensure_ascii=False))
        return (len("".join(parts).encode("utf-8")) + 2) // 4

    async def __call__(
        self,
        messages: list[Msg],
        tools: list[dict] | None = None,
    ) -> ChatResponse:
        """模型共用的调用入口。"""
        return await self._call_api(
            model_name=self.model,
            messages=messages,
            tools=tools,
        )

    @abstractmethod
    async def _call_api(
        self, model_name: str, messages: list[Msg], tools: list[dict] | None = None
    ) -> ChatResponse:
        """由子类发送请求并提取回复文本。"""

    async def stream(
        self, messages: list[Msg], tools: list[dict] | None = None
    ) -> AsyncIterator[ChatResponse]:
        """
        逐个接收返回的chunk,每次接收到textblock的时候给上层返回
        同时通过acc_res 接收所有的chunk,在最后一次性返回（并增加is_last的标识）。
        """

        acc_res = _StreamAccumulator()

        async for chunk in self._stream_api(
            model_name=self.model, messages=messages, tools=tools
        ):
            # 先累积，再返回chunk,因为有些没有内容的块，可能有其他的信息
            acc_res.append_chat_response(chunk)
            acc_res.id = chunk.id

            if not chunk.content:
                continue

            yield chunk

        yield acc_res.build()

    @abstractmethod
    def _stream_api(
        self, model_name: str, messages: list[Msg], tools: list[dict] | None = None
    ) -> AsyncIterator[ChatResponse]:
        """由具体模型实现流式调用。"""
