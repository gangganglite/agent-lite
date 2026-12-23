from pydantic import BaseModel, Field

from agentcore._utils._common import _generate_id
from agentcore.message import (
    ContentBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)


class ReplyContext(BaseModel):
    """当前一次 Agent 回复的运行状态（agent执行完一轮任务是一个reply_id ,非一次llm回复）"""

    reply_id: str = Field(default_factory=_generate_id)
    """当前回复的 ID，同时也是最终助手消息的 ID。"""

    cur_iter: int = 0
    """当前回复已经完成的推理与执行轮数。"""


class AgentState(BaseModel):
    session_id: str = Field(default_factory=_generate_id)
    """当前会话的唯一标识。"""

    summary: str | list[TextBlock] = ""
    """已经压缩的历史上下文摘要。"""

    context: list[Msg] = Field(default_factory=list)
    """尚未压缩的历史消息和当前轮次已产生的消息。"""

    reply_context: ReplyContext = Field(
        default_factory=ReplyContext,
    )
    """当前回复的运行状态。"""

    def append_context(
        self,
        name: str,
        blocks: list[ContentBlock],
    ) -> None:
        """将内容块追加到当前回复对应的助手消息。"""

        message = self.get_reply_message(name)

        if message is not None:
            message.content.extend(blocks)
        else:
            self.context.append(
                Msg(
                    id=self.reply_context.reply_id,
                    role="assistant",
                    name=name,
                    content=blocks,
                )
            )

    @property
    def reply_id(self) -> str:
        return self.reply_context.reply_id

    @reply_id.setter
    def reply_id(self, value: str) -> None:
        self.reply_context.reply_id = value

    @property
    def cur_iter(self) -> int:
        return self.reply_context.cur_iter

    @cur_iter.setter
    def cur_iter(self, value: int) -> None:
        self.reply_context.cur_iter = value

    def clear_context(self) -> None:
        """清空上下文。"""
        self.context.clear()
        self.summary = ""
        self.reply_context = ReplyContext()

    def get_unfinished_tool_calls(self, name: str) -> list[ToolCallBlock]:
        """返回本次回复中尚未收到执行结果的工具调用。"""
        msg = self.get_reply_message(name)
        if msg is None:
            return []
        completed = {b.id for b in msg.content if isinstance(b, ToolResultBlock)}
        return [call for call in msg.get_tool_calls() if call.id not in completed]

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
                if message.id == self.reply_context.reply_id
                if message.role == "assistant"
                and (name is None or message.name == name)
            ),
            None,
        )
