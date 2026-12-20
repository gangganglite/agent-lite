from typing import Self

from pydantic import BaseModel, Field

from agentcore.message import Msg
from agentcore.message._base import MessageUsage


class AgentState(BaseModel):
    context: list[Msg] = Field(default_factory=list)
    """The uncompressed conversation context, which will be fed into the LLM"""

    def append_context(self, msg: Msg) -> None:
        """添加消息到上下文。"""
        self.context.append(msg)

    def clear_context(self) -> None:
        """清空上下文。"""
        self.context.clear()

    # @property
    # def reply_id(self) -> str:
    #     """The reply id of the current reply."""
    #     return self.reply_context.reply_id

    def get_reply_message(self, name: str | None = None) -> Msg | None:
        """Find this agent's current reply, even after later messages.

        Args:
            name (`str | None`):
                Optionally restrict the current reply to its author.

        Returns:
            `Msg | None`:
                The matching current reply, or ``None`` if absent.
        """
        return next(
            (
                message
                for message in reversed(self.context)
                # if message.id == self.reply_id
                if message.role == "assistant"
                and (name is None or message.name == name)
            ),
            None,
        )

