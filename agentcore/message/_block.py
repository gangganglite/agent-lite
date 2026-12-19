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

