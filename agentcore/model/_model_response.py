from dataclasses import dataclass, field
from enum import StrEnum

from agentcore._utils._common import _generate_id, _generate_timestamp
from agentcore._utils._mixin import DictMixin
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

    content: str
    """The content of the chat response, which can include text blocks,
    tool use blocks, or thinking blocks."""

    is_last: bool
    """Whether this response is the last response, if `Ture`, the content will
    be the complete response, otherwise the content is a partial response"""

    id: str = field(default_factory=_generate_id)
    """The unique identifier."""

    created_at: str = field(default_factory=_generate_timestamp)
    """When the response was created"""



    usage: ChatUsage | None = field(default_factory=lambda: None)
    """The usage information of the chat response, if available."""

    finished_reason: FinishedReason = field(
        default_factory=lambda: FinishedReason.COMPLETED,
    )
    """The finished reason of the chat response, available when `is_last`
    is `True`."""
