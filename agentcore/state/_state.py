from pydantic import BaseModel, Field

from agentcore.message import Msg


class AgentState(BaseModel):
    context: list[Msg] = Field(default_factory=list)
    """The uncompressed conversation context, which will be fed into the LLM"""

    def append_context(self, msg: Msg) -> None:
        """添加消息到上下文。"""
        self.context.append(msg)

    def clear_context(self) -> None:
        """清空上下文。"""
        self.context.clear()