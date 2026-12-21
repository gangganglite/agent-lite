from typing import AsyncIterator, Any, TypeAlias, Self

from agentcore.message import ToolCallBlock, ThinkingBlock, TextBlock
from agentcore.model._model_response import FinishedReason, ChatResponse
from agentcore.model._model_usage import ChatUsage
from pydantic import Field

_UNKNOWN_TOOL_NAME = "unknown"


_CHAT_TERMINAL_REASONS = (
    "stop",
    "length",
    "tool_calls",
    "content_filter",
    "function_call",
    "sensitive",
)

def _chat_finish_reason(choices: list) -> FinishedReason:
    """Normalize the finish reason of the selected chat choice."""
    reason = getattr(choices[0], "finish_reason", None) if choices else None
    if reason in ("content_filter", "sensitive"):
        return FinishedReason.CONTENT_FILTER
    if reason == "length":
        return FinishedReason.LENGTH
    return FinishedReason.COMPLETED


async def _iter_chat_choices(
    stream: AsyncIterator[Any],
) -> AsyncIterator[tuple[Any, Any | None]]:
    """
    Read choice zero to its terminal chunk and retain trailing usage.
    该函数可以解决一些问题：
    - 意外中断：流结束了，但是没有收到 finish_reason，可能导致不完整的回答被当作完整回答保存。
    - 多个候选响应：只处理 index == 0 的候选响应。
    - 结束后的数据：收到结束标志后，可以继续接收 usage，同时忽略后续的内容增量。
    """
    finished = False
    async for chunk in stream:
        choice = next(
            (c for c in chunk.choices if getattr(c, "index", 0) == 0),
            None,
        )
        if choice is None or finished:
            yield chunk, None
            continue
        finished = choice.finish_reason in _CHAT_TERMINAL_REASONS
        yield chunk, choice

    # The SDK consumes [DONE] and also stops iterating on transport EOF.
    if not finished:
        raise EOFError("Chat completion stream ended without a finish_reason.")

class _AccTextBlock(TextBlock):
    """The accumulating counterpart of ``TextBlock``, whose ``text`` field
    holds the incremental fragments until they are joined in ``build``."""

    text: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, block: TextBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`TextBlock`):
                The delta block to collect.
        """
        self.text.append(block.text)

    def build(self) -> TextBlock:
        """Join the fragments into a plain ``TextBlock``."""
        return TextBlock(**{**self.model_dump(), "text": "".join(self.text)})



class _AccThinkingBlock(ThinkingBlock):
    """The accumulating counterpart of ``ThinkingBlock``, whose ``thinking``
    field holds the incremental fragments until they are joined in
    ``build``."""

    thinking: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, block: ThinkingBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`ThinkingBlock`):
                The delta block to collect.
        """
        self.thinking.append(block.thinking)
        # Provider-specific extras (e.g. Anthropic's ``signature``) are
        # often only emitted on the closing delta of the block.
        for key, value in (block.model_extra or {}).items():
            if value is not None:
                setattr(self, key, value)

    def build(self) -> ThinkingBlock:
        """Join the fragments into a plain ``ThinkingBlock``."""
        return ThinkingBlock(
            **{**self.model_dump(), "thinking": "".join(self.thinking)},
        )


class _AccToolCallBlock(ToolCallBlock):
    """The accumulating counterpart of ``ToolCallBlock``, whose ``input``
    field holds the incremental JSON fragments until they are joined in
    ``build``."""

    name: str
    input: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, block: ToolCallBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`ToolCallBlock`):
                The delta block to collect.
        """
        self.input.append(block.input)
        # Most providers carry ``name`` on the opening delta only, but some
        # send an empty one first and fill the name in afterwards. The
        # adapters record ``"unknown"`` for a delta without a name, so that
        # placeholder must not win over a name that arrives later.
        if block.name and self.name in ("", _UNKNOWN_TOOL_NAME):
            self.name = block.name

    def build(self) -> ToolCallBlock:
        """Join the fragments into a plain ``ToolCallBlock``."""
        return ToolCallBlock(
            **{**self.model_dump(), "input": "".join(self.input)},
        )

_AccBlock: TypeAlias = (
    _AccTextBlock | _AccThinkingBlock | _AccToolCallBlock
)

class _StreamAccumulator:
    """Accumulates the streaming ``ChatResponse`` deltas of one model call.

    Each block keeps its deltas in a fragment list that is joined exactly
    once in ``build``, which makes the accumulation O(n) in the total
    payload size. The ``ChatResponse.append_chat_response`` it replaces
    grows the blocks with ``block.field += delta`` instead, which is
    O(n^2) for large payloads (e.g. tool call arguments of 100k+ chars)
    and can block the event loop long enough to drop the connection.
    """

    def __init__(self) -> None:
        """Initialize an empty accumulator."""
        # Keyed by block id, the insertion order is the block order
        self._blocks: dict[str, _AccBlock] = {}

        self.id: str | None = None
        """The id of the latest delta, if any."""

        self.usage: ChatUsage | None = None
        """The usage of the latest delta that reported one, if any."""

        self.finished_reason: FinishedReason = FinishedReason.COMPLETED
        """The finished reason to report in ``build``."""

    def append_chat_response(self, chat_response: ChatResponse) -> Self:
        """Collect one delta chunk in constant time per block.

        Args:
            chat_response (`ChatResponse`):
                The streaming delta chunk to collect.
        """
        for block in chat_response.content:
            acc = self._blocks.get(block.id)
            if acc is not None and acc.type != block.type:
                acc = None

            if acc is None:
                # Seed the accumulator with every field of the delta, so
                # that the ones it does not accumulate are carried over.
                fields = block.model_dump()
                if isinstance(block, TextBlock):
                    acc = _AccTextBlock(**{**fields, "text": []})
                elif isinstance(block, ThinkingBlock):
                    acc = _AccThinkingBlock(**{**fields, "thinking": []})
                elif isinstance(block, ToolCallBlock):
                    acc = _AccToolCallBlock(**{**fields, "input": []})
                else:
                    # ``source`` is not emptied here, ``append`` replaces
                    # it with a byte accumulator for audio streams.
                    acc = _AccDataBlock(**fields)
                self._blocks[block.id] = acc

            # The type check above guarantees the accumulator and the
            # delta block are of the same kind.
            acc.append(block)  # type: ignore[arg-type]

        if chat_response.usage:
            self.usage = chat_response.usage

        if chat_response.finished_reason != FinishedReason.COMPLETED:
            self.finished_reason = chat_response.finished_reason

        return self

    def build(self) -> ChatResponse:
        """Join the fragments of every block into a final response."""
        kwargs: dict[str, Any] = {}
        if self.id is not None:
            kwargs["id"] = self.id

        return ChatResponse(
            content=[_.build() for _ in self._blocks.values()],
            is_last=True,
            usage=self.usage,
            finished_reason=self.finished_reason,
            **kwargs,
        )
