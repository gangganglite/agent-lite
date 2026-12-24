from typing import Any, Literal, Sequence, Self, List

from pydantic import BaseModel, Field

from agentcore._utils._common import _generate_id, _generate_timestamp
from agentcore.message._block import TextBlock, ContentBlock, ToolCallBlock
from agentcore.types._reply import ReplyFinishedReason


def _join_text_blocks(
    content: Sequence[ContentBlock],
    separator: str = "\n",
) -> str:
    """Separate independent text blocks and join continuations verbatim."""
    parts = []
    for block in content:
        if isinstance(block, TextBlock):
            if parts and not block.continues_text:
                parts.append(separator)
            parts.append(block.text)
    return "".join(parts)


def _to_blocks(
    content: str | List[ContentBlock],
) -> List[ContentBlock]:
    if isinstance(content, str):
        return [TextBlock(text=content)]

    return content

class MessageUsage(BaseModel):
    """The token usage information of a message."""

    input_tokens: int
    """The number of input tokens."""
    output_tokens: int
    """The number of output tokens."""
    cache_input_tokens: int = 0
    """The number of input tokens read from the prompt cache."""
    cache_creation_input_tokens: int = 0
    """The number of input tokens used to create the prompt cache."""



class Msg(BaseModel):
    """The message class in AgentScope, responsible for information storage
    and transmission among different agents."""

    # =========================================================================
    # The fields that will be fed into the context
    # =========================================================================

    name: str
    """The name of the sender."""
    content: list[ContentBlock]
    """The message content as a list of content blocks."""
    role: Literal["user", "assistant", "system"]
    """The role of the sender."""
    id: str = Field(default_factory=_generate_id)
    """The message identifier."""

    created_at: str = Field(default_factory=_generate_timestamp)
    """The creation time of the message"""

    finished_at: str | None = Field(default=None)
    """The finished time of the message"""

    usage: MessageUsage | None = Field(default=None)
    """The token usage information of the message"""

    structured_output: dict[str, Any] | None = Field(default=None)
    """Validated structured output produced by the Agent, when requested."""

    finished_reason: ReplyFinishedReason | None = Field(default=None)
    """Msg 还可以表示用户消息、系统消息，因此有些msg的finished_reason为None
    Terminal reason of this reply, including output-length truncation.
    ``None`` until the reply ends."""

    def get_text_content(self, separator: str = "\n") -> str:
        """Join all top-level TextBlocks, returning "" if none are present.

        Use ``has_content_blocks("text")`` to distinguish missing text
        blocks from text blocks containing empty strings.
        """
        return _join_text_blocks(self.content, separator)

    def get_tool_calls(self) -> list[ToolCallBlock]:
        return [
            block
            for block in self.content
            if isinstance(block, ToolCallBlock)
        ]

    def append_usage(self, usage: MessageUsage) -> Self:
        """Accumulate the token usage of one model call into this message.

        The message keeps a copy of ``usage``, so the object handed over by
        the caller is never adopted and keeps its own value.

        Args:
            usage (`Usage`):
                The token usage to be accumulated.
        """
        if self.usage is None:
            self.usage = usage.model_copy()
        else:
            self.usage.input_tokens += usage.input_tokens
            self.usage.output_tokens += usage.output_tokens
            self.usage.cache_input_tokens += usage.cache_input_tokens
            self.usage.cache_creation_input_tokens += (
                usage.cache_creation_input_tokens
            )
        return self


def UserMsg(
    name: str,
    content: str | list[TextBlock],
    created_at: str | None = None,
    finished_at: str | None = None,
    id: str | None = None,
) -> Msg:
    """Create a user message with role ``"user"``.

    Args:
        name (`str`):
            The name of the sender.
        content (`str | list[TextBlock | DataBlock]`):
            The message content. A plain string will be automatically wrapped
            in a :class:`TextBlock`. Only :class:`TextBlock` and
            :class:`DataBlock` are allowed for user messages.
        metadata (`dict | None`, optional):
            Arbitrary key-value metadata attached to the message. Defaults to
            an empty dict when not provided.
        created_at (`str | None`, optional):
            ISO-format timestamp for when the message was created. Defaults to
            the current time when not provided.
        finished_at (`str | None`, optional):
            ISO-format timestamp for when the message was finished. Defaults to
            the same value as ``created_at`` when not provided.
        finished_reason (`ReplyFinishedReason | None`, optional):
            The reason the message was finished. Defaults to ``None`` when not
            provided.
        id (`str | None`, optional):
            A unique identifier for the message. A random UUID hex string is
            generated when not provided.

    Returns:
        `Msg`:
            A :class:`Msg` instance with ``role="user"``.
    """
    created_at = created_at or _generate_timestamp()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="user",
        created_at=created_at,
        finished_at=finished_at,
        id=id or _generate_id(),
    )


def AssistantMsg(
    name: str,
    content: str | List[ContentBlock],
    created_at: str | None = None,
    finished_at: str | None = None,
    id: str | None = None,
    finished_reason: ReplyFinishedReason | None = None,
    structured_output: dict[str, Any] | None = None,
) -> Msg:
    """Create a user message with role ``"user"``.

    Args:
        name (`str`):
            The name of the sender.
        content (`str | list[TextBlock | DataBlock]`):
            The message content. A plain string will be automatically wrapped
            in a :class:`TextBlock`. Only :class:`TextBlock` and
            :class:`DataBlock` are allowed for user messages.
        metadata (`dict | None`, optional):
            Arbitrary key-value metadata attached to the message. Defaults to
            an empty dict when not provided.
        created_at (`str | None`, optional):
            ISO-format timestamp for when the message was created. Defaults to
            the current time when not provided.
        finished_at (`str | None`, optional):
            ISO-format timestamp for when the message was finished. Defaults to
            the same value as ``created_at`` when not provided.
        finished_reason (`ReplyFinishedReason | None`, optional):
            The reason the message was finished. Defaults to ``None`` when not
            provided.
        id (`str | None`, optional):
            A unique identifier for the message. A random UUID hex string is
            generated when not provided.

    Returns:
        `Msg`:
            A :class:`Msg` instance with ``role="user"``.
    """
    created_at = created_at or _generate_timestamp()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="assistant",
        created_at=created_at,
        finished_at=finished_at,
        id=id or _generate_id(),
        finished_reason=finished_reason,
        structured_output=structured_output,
    )


def SystemMsg(
    name: str,
    content: str | list[TextBlock],
    created_at: str | None = None,
    finished_at: str | None = None,
    id: str | None = None,
) -> Msg:
    """Create a user message with role ``"user"``.

    Args:
        name (`str`):
            The name of the sender.
        content (`str | list[TextBlock | DataBlock]`):
            The message content. A plain string will be automatically wrapped
            in a :class:`TextBlock`. Only :class:`TextBlock` and
            :class:`DataBlock` are allowed for user messages.
        metadata (`dict | None`, optional):
            Arbitrary key-value metadata attached to the message. Defaults to
            an empty dict when not provided.
        created_at (`str | None`, optional):
            ISO-format timestamp for when the message was created. Defaults to
            the current time when not provided.
        finished_at (`str | None`, optional):
            ISO-format timestamp for when the message was finished. Defaults to
            the same value as ``created_at`` when not provided.
        finished_reason (`ReplyFinishedReason | None`, optional):
            The reason the message was finished. Defaults to ``None`` when not
            provided.
        id (`str | None`, optional):
            A unique identifier for the message. A random UUID hex string is
            generated when not provided.

    Returns:
        `Msg`:
            A :class:`Msg` instance with ``role="user"``.
    """
    created_at = created_at or _generate_timestamp()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="system",
        created_at=created_at,
        finished_at=finished_at,
        id=id or _generate_id(),
    )
