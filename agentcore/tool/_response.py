"""统一的工具执行结果。"""

from __future__ import annotations

from collections.abc import AsyncIterable, Iterable
from typing import Any

from pydantic import BaseModel, Field

from agentcore._utils._common import _generate_id
from agentcore.message import TextBlock, ToolResultState


class ToolChunk(BaseModel):
    """工具执行过程中的一个增量结果。"""

    content: list[TextBlock] = Field(default_factory=list)
    state: ToolResultState = ToolResultState.RUNNING
    is_last: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=_generate_id)


class ToolResponse(BaseModel):
    """工具执行完成后的完整结果。"""

    content: list[TextBlock] = Field(default_factory=list)
    state: ToolResultState = ToolResultState.SUCCESS
    metadata: dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=_generate_id)

    def append_chunk(self, chunk: ToolChunk) -> "ToolResponse":
        """累积一个增量结果，并保留最严重的失败状态。"""
        self.content.extend(block.model_copy() for block in chunk.content)
        self.metadata.update(chunk.metadata)

        if chunk.state == ToolResultState.ERROR:
            self.state = ToolResultState.ERROR
        elif (
            self.state != ToolResultState.ERROR
            and chunk.state == ToolResultState.INTERRUPTED
        ):
            self.state = ToolResultState.INTERRUPTED
        elif (
            self.state not in {
                ToolResultState.ERROR,
                ToolResultState.INTERRUPTED,
            }
            and chunk.state == ToolResultState.DENIED
        ):
            self.state = ToolResultState.DENIED
        return self

    def get_text_content(self) -> str:
        """返回结果中的文本。"""
        return "".join(block.text for block in self.content)


def normalize_tool_output(value: Any) -> ToolChunk:
    """将普通 Python 返回值转换成一个完整的文本块。"""
    if isinstance(value, ToolChunk):
        return value

    if isinstance(value, TextBlock):
        content = [value]
    elif isinstance(value, str):
        content = [TextBlock(text=value)]
    elif value is None:
        content = [TextBlock(text="")]
    else:
        import json

        content = [
            TextBlock(
                text=json.dumps(value, ensure_ascii=False, default=str),
            )
        ]

    return ToolChunk(
        content=content,
        state=ToolResultState.SUCCESS,
        is_last=True,
    )


async def iterate_tool_output(value: Any):
    """把普通值或异步迭代器统一转换成 ToolChunk 流。"""
    if isinstance(value, AsyncIterable):
        async for chunk in value:
            yield normalize_tool_output(chunk)
        return

    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        for chunk in value:
            yield normalize_tool_output(chunk)
        return

    yield normalize_tool_output(value)
