from typing import Any

from pydantic import BaseModel, Field

from agentcore._utils._common import _generate_id
from agentcore.message import (
    ContentBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
)
from agentcore.permission import PermissionContext


class ReplyContext(BaseModel):
    """当前一次 Agent 回复的运行状态（agent执行完一轮任务是一个reply_id ,非一次llm回复）"""

    reply_id: str = Field(default_factory=_generate_id)
    """当前回复的 ID，同时也是最终助手消息的 ID。"""

    seen_tool_ids: set[str] = Field(default_factory=set)
    """本轮已经接收过的工具调用 ID，防止压缩后重复提交。"""

    cur_iter: int = 0
    """当前回复已经完成的推理与执行轮数。"""

    structured_schema: dict[str, Any] | None = None
    """当前回复要求的结构化输出 Schema。"""

    structured_output: dict[str, Any] | None = None
    """已经通过校验的结构化结果。"""

    structured_attempts: int = 0
    """结构化输出已经尝试的次数。"""


class AgentState(BaseModel):
    permission_context: PermissionContext = Field(default_factory=PermissionContext)
    """当前会话的工具权限配置。"""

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

    def remember_tool_call(self, tool_call_id: str) -> None:
        """记录本轮已经接收过的工具调用 ID。"""
        if not tool_call_id:
            raise ValueError("tool_call_id 不能为空")
        self.reply_context.seen_tool_ids.add(tool_call_id)

    def has_seen_tool_call(self, tool_call_id: str) -> bool:
        """判断本轮是否已经接收过指定工具调用 ID。"""
        return tool_call_id in self.reply_context.seen_tool_ids

    def get_unfinished_tool_calls(
        self,
        name: str | None = None,
    ) -> list[ToolCallBlock]:
        """返回本次回复中尚未收到执行结果的工具调用。"""
        msg = self.get_reply_message(name)
        if msg is None:
            return []
        completed = {b.id for b in msg.content if isinstance(b, ToolResultBlock)}
        return [call for call in msg.get_tool_calls() if call.id not in completed]

    def has_awaiting_tool_calls(self, name: str | None = None) -> bool:
        """判断是否有等待人工确认或外部执行结果的工具调用。"""
        return bool(self.get_awaiting_tool_calls(name))

    def get_awaiting_tool_calls(
        self,
        name: str | None = None,
    ) -> list[ToolCallBlock]:
        """返回仍等待外部处理的工具调用。"""
        message = self.get_reply_message(name)
        if message is None:
            return []
        result_ids = {
            block.id for block in message.content if isinstance(block, ToolResultBlock)
        }
        return [
            call
            for call in self.get_unfinished_tool_calls(name)
            if call.state == ToolCallState.ASKING
            or (call.state == ToolCallState.SUBMITTED and call.id not in result_ids)
        ]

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
