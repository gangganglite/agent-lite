import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from pydantic import BaseModel, ValidationError

from agentcore.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentcore.exception import StructuredOutputError
from agentcore.model._model_response import ChatResponse
from agentcore.model._structured_response import StructuredResponse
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

    async def generate_structured_output(
        self,
        messages: list[Msg],
        structured_model: type[BaseModel],
        *,
        max_attempts: int = 3,
    ) -> StructuredResponse:
        """请求模型调用结构化输出工具并校验结果。"""
        if not messages:
            raise ValueError("messages 不能为空")
        if not isinstance(structured_model, type) or not issubclass(
            structured_model,
            BaseModel,
        ):
            raise TypeError("structured_model 必须是 Pydantic BaseModel 子类")
        if max_attempts < 1:
            raise ValueError("max_attempts 必须大于 0")

        tool = {
            "type": "function",
            "function": {
                "name": "GenerateStructuredOutput",
                "description": "生成符合 Schema 的最终结构化结果",
                "parameters": structured_model.model_json_schema(),
            },
        }
        working = list(messages)
        last_error = "模型没有调用结构化输出工具"

        for _ in range(max_attempts):
            response = await self(messages=working, tools=[tool])
            call = next(
                (
                    block
                    for block in response.content
                    if isinstance(block, ToolCallBlock)
                    and block.name == "GenerateStructuredOutput"
                ),
                None,
            )
            if call is None:
                last_error = "模型没有调用结构化输出工具"
            else:
                try:
                    payload = json.loads(call.input)
                    if not isinstance(payload, dict):
                        raise ValueError("结构化输出必须是 JSON 对象")
                    result = structured_model.model_validate(payload)
                    return StructuredResponse(
                        content=result.model_dump(mode="json"),
                        usage=response.usage,
                        finished_reason=response.finished_reason,
                    )
                except (ValueError, ValidationError) as error:
                    last_error = f"结构化输出校验失败：{error}"

            working = [
                *working,
                AssistantMsg(
                    name="assistant",
                    content=response.content,
                ),
                UserMsg(
                    name="system",
                    content=(
                        f"{last_error}。请重新调用 GenerateStructuredOutput，"
                        "只提交符合 Schema 的 JSON 参数。"
                    ),
                ),
            ]

        raise StructuredOutputError(
            f"结构化输出失败，已尝试 {max_attempts} 次：{last_error}"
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
