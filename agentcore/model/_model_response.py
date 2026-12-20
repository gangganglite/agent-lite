from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Any, Sequence, Self, List

from agentcore._utils._common import _generate_id, _generate_timestamp
from agentcore._utils._mixin import DictMixin
from agentcore.message._base import _join_text_blocks
from agentcore.message._block import (
    ContentBlock,
    ResponseBlock,
    ToolCallBlock,
    TextBlock, ThinkingBlock,
)
from agentcore.model._model_usage import ChatUsage

class FinishedReason(StrEnum):
    """The finished reason of the model response."""

    INTERRUPTED = "interrupted"
    """The model response is interrupted by the asyncio.CancelledError."""

    COMPLETED = "completed"
    """The model response is completed."""

    CONTENT_FILTER = "content_filter"
    """Generation ended at a provider content filter."""

    LENGTH = "length"
    """Generation stopped at the provider's output token limit."""

@dataclass
class ChatResponse(DictMixin):
    """The response of chat models."""

    content: List[ResponseBlock]
    """The content of the chat response, which can include text blocks,
    tool use blocks, or thinking blocks."""

    is_last: bool
    """Whether this response is the last response, if `Ture`, the content will
    be the complete response, otherwise the content is a partial response"""

    id: str = field(default_factory=_generate_id)
    """The unique identifier."""

    created_at: str = field(default_factory=_generate_timestamp)
    """When the response was created"""

    type: Literal["chat_response"] = field(
        default_factory=lambda: "chat_response",
    )
    """The type of the response, which is always 'chat_response'."""

    usage: ChatUsage | None = field(default_factory=lambda: None)
    """The usage information of the chat response, if available."""

    finished_reason: FinishedReason = field(
        default_factory=lambda: FinishedReason.COMPLETED,
    )
    """The finished reason of the chat response, available when `is_last`
    is `True`."""

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        '''
        这是为了避免模型内容被过滤时，留下尚未生成完整的工具调用参数。
        :return:
        '''
        if (
                self.is_last
                and self.finished_reason == FinishedReason.CONTENT_FILTER
        ):
            self.content = [
                block
                for block in self.content
                if not isinstance(block, ToolCallBlock)
            ]

    def append_text(self, text: str, block_id: str | None = None) -> Self:
        """Append text to the current response."""
        for block in self.content:
            if isinstance(block, TextBlock) and (
                block_id is None or block_id == block.id
            ):
                block.text += text
                return self

        # Append a new block
        assert isinstance(self.content, list)
        self.content.append(
            TextBlock(text=text, id=block_id or _generate_id()),
        )
        return self

    def append_thinking(
        self,
        thinking: str,
        block_id: str | None = None,
    ) -> Self:
        for block in self.content:
            if isinstance(block, ThinkingBlock) and (
                block_id is None or block_id == block.id
            ):
                block.thinking += thinking
                return self

        # Append a new block
        assert isinstance(self.content, list)
        self.content.append(
            ThinkingBlock(thinking=thinking, id=block_id or _generate_id()),
        )
        return self

    def append_tool_call(
        self,
        block_id: str,
        name: str,
        input: str,
    ) -> Self:
        '''
        每次可能获取到的是一部分，因此最后需要累积或者创建新的
        :param block_id:
        :param name:
        :param input:
        :return:
        '''

        for block in self.content:

            if (
                    isinstance(block, ToolCallBlock)
                    and block.id == block_id
            ):
                block.input += input
                return self
        # Append a new block
        assert isinstance(self.content, list)
        self.content.append(
            ToolCallBlock(
                id=block_id,
                name=name,
                input=input,
            )
        )

        return self

    def append_chat_response(
        self,
        response: Self,
    ) -> Self:

        for block in response.content:

            if isinstance(block, TextBlock):

                self.append_text(
                    text=block.text,
                    block_id=block.id,
                )

            elif isinstance(block, ThinkingBlock):

                self.append_thinking(
                    thinking=block.thinking,
                    block_id=block.id,
                )

            elif isinstance(block, ToolCallBlock):

                self.append_tool_call(
                    block_id=block.id,
                    name=block.name,
                    input=block.input,
                )

        if response.usage is not None:
            self.usage = response.usage

        return self

    def get_text_content(
        self,
        separator: str = "\n",
    ) -> str:

        return _join_text_blocks(
            self.content,
            separator,
        )