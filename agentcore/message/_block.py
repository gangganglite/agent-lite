from typing import Literal, Any

from pydantic import BaseModel, Field

from agentcore._utils._common import _generate_id, _generate_timestamp


class TextBlock(BaseModel):
    """The text block."""

    type: Literal["text"] = "text"
    """The type of the text block, which is always 'text'."""
    text: str
    """The text content of the block."""
    continues_text: bool = Field(default=False, exclude_if=lambda v: not v)
    # """Join to the previous text without inserting a separator."""
    id: str = Field(default_factory=_generate_id)
    """The unique identifier of the block."""
    created_at: str = Field(default_factory=_generate_timestamp)
    """The creation time of the block"""
    finished_at: str | None = None
    """The finished time of the block"""

class ToolCallBlock(BaseModel):
    """The tool call block."""


    type: Literal["tool_call"] = "tool_call"
    """The type of the tool call block, which is always 'tool_call'."""
    id: str
    """The unique identifier of the tool call block."""
    name: str
    """The name of the tool to be called."""
    input: str


class ToolResultBlock(BaseModel):
    """The tool result block."""


    type: Literal["tool_result"] = "tool_result"
    """The type of the tool result block, which is always 'tool_result'."""
    id: str
    """The unique identifier of the tool result block."""
    name: str
    """The name of the tool."""
    output: str
    """The output of the tool, which can be a raw string of a list of
    text and multimodal blocks."""

class ThinkingBlock(BaseModel):
    """The thinking block.

    Allows extra provider-specific fields (e.g. Anthropic's ``signature``,
    ``redacted_thinking_data``) via ``extra="allow"`` so that model
    implementations can pass arbitrary metadata without subclassing.

    .. note::
        Anthropic's ``redacted_thinking`` blocks are also stored as
        ``ThinkingBlock`` instances with ``thinking=""`` and the
        encrypted payload in the ``redacted_thinking_data`` extra
        field. Callers filtering by ``type=="thinking"`` (e.g.
        ``get_content_blocks``) will receive both visible and
        redacted blocks.
    """


    type: Literal["thinking"] = "thinking"
    """The type of the thinking block, which is always 'thinking'."""
    thinking: str
    """The thinking content of the block."""
    id: str = Field(default_factory=_generate_id)
    """The unique identifier of the block."""
    created_at: str = Field(default_factory=_generate_timestamp)
    """The creation time of the block"""
    finished_at: str | None = None
    """The finished time of the block"""

ContentBlock = (
    TextBlock
    | ThinkingBlock
    | ToolCallBlock
    | ToolResultBlock
)

ResponseBlock = (
    TextBlock
    | ThinkingBlock
    | ToolCallBlock
)
