"""一次回复中的事件。reply_id 与最终助手消息的 id 相同。"""

from dataclasses import dataclass

from pydantic import BaseModel, StrictBool

from ..message import Msg, ToolCallBlock, ToolResultState
from ..model import ChatResponse, FinishedReason
from ..tool import ToolChunk
from ..types import ReplyFinishedReason


@dataclass(frozen=True)
class AgentEvent:
    reply_id: str


@dataclass(frozen=True)
class ReplyStartEvent(AgentEvent):
    name: str
    session_id: str


@dataclass(frozen=True)
class ReplyEndEvent(AgentEvent):
    finished_reason: ReplyFinishedReason
    session_id: str


@dataclass(frozen=True)
class ModelCallStartEvent(AgentEvent):
    call_no: int
    model_name: str


@dataclass(frozen=True)
class ModelDeltaEvent(AgentEvent):
    call_no: int
    chunk: ChatResponse


@dataclass(frozen=True)
class ModelCallEndEvent(AgentEvent):
    call_no: int
    finished_reason: FinishedReason | None  # 请求失败时没有模型结束原因
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class ToolResultStartEvent(AgentEvent):
    tool_call_id: str
    tool_call_name: str


@dataclass(frozen=True)
class ToolResultDeltaEvent(AgentEvent):
    tool_call_id: str
    tool_call_name: str
    chunk: ToolChunk


@dataclass(frozen=True)
class ToolResultEndEvent(AgentEvent):
    tool_call_id: str
    tool_call_name: str
    success: bool
    state: ToolResultState = ToolResultState.SUCCESS


@dataclass(frozen=True)
class RequireUserConfirmEvent(AgentEvent):
    tool_calls: list[ToolCallBlock]


class ConfirmResult(BaseModel):
    confirmed: StrictBool
    tool_call: ToolCallBlock


@dataclass(frozen=True)
class UserConfirmResultEvent(AgentEvent):
    confirm_results: list[ConfirmResult]


@dataclass(frozen=True)
class UserInterruptEvent(AgentEvent):
    pass


ReplyInput = str | Msg | list[Msg] | UserConfirmResultEvent | UserInterruptEvent
