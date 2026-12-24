from dataclasses import dataclass, field
from typing import Any

from agentcore._utils._common import _generate_id, _generate_timestamp
from agentcore.model._model_response import FinishedReason
from agentcore.model._model_usage import ChatUsage


@dataclass
class StructuredResponse:
    """模型生成并通过校验后的结构化结果。"""

    content: dict[str, Any]
    id: str = field(default_factory=_generate_id)
    created_at: str = field(default_factory=_generate_timestamp)
    usage: ChatUsage | None = None
    finished_reason: FinishedReason = FinishedReason.COMPLETED
