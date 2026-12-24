from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ValidationError

from agentcore.message import TextBlock, ToolResultState
from agentcore.permission import PermissionBehavior, PermissionDecision
from agentcore.tool import ToolBase, ToolChunk


class GenerateStructuredOutputTool(ToolBase):
    """将模型最终的工具参数校验为指定的 Pydantic 输出模型。"""

    name = "GenerateStructuredOutput"
    description = (
        "生成最终结构化输出。调用此工具时，参数必须完全符合给定的 Schema。"
    )
    is_read_only = True
    is_concurrency_safe = True
    is_state_injected = True
    is_internal = True

    def __init__(self, structured_model: type[BaseModel]) -> None:
        super().__init__()
        self.structured_model = structured_model

    @property
    def input_schema(self) -> dict[str, Any]:
        schema = deepcopy(self.structured_model.model_json_schema())
        schema.pop("title", None)
        return schema

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="结构化输出工具自动允许执行",
        )

    async def call(
        self,
        _agent_state,
        **kwargs: Any,
    ) -> ToolChunk:
        _agent_state.reply_context.structured_attempts += 1
        try:
            result = self.structured_model.model_validate(kwargs)
        except ValidationError as error:
            message = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in error.errors()
            )
            return ToolChunk(
                content=[TextBlock(text=f"结构化输出校验失败：{message}")],
                state=ToolResultState.ERROR,
                is_last=True,
            )

        _agent_state.reply_context.structured_output = result.model_dump(
            mode="json"
        )
        return ToolChunk(
            content=[TextBlock(text="结构化输出生成成功。")],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )
