import inspect
from collections.abc import Callable
from typing import Any

from agentcore.permission import PermissionContext, PermissionDecision
from agentcore.tool._base import ToolBase
from agentcore.tool._utils import _create_params_model


class FunctionTool(ToolBase):
    def __init__(
        self,
        func: Callable,
        name: str | None = None,
        description: str | None = None,
        *,
        is_read_only: bool = False,
        permission: PermissionDecision | None = None,
    ):
        self.func = func
        self.is_read_only = is_read_only
        self._permission = permission

        self.name = name or func.__name__

        self.description = description or inspect.getdoc(func) or ""

        self.params_model = _create_params_model(func)

        self.input_schema = self.params_model.model_json_schema()

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Return an explicit decision or ask for confirmation by default."""
        if self._permission is not None:
            return self._permission
        return await super().check_permissions(tool_input, context)

    async def call(self, **kwargs: Any) -> Any:
        params = self.params_model.model_validate(kwargs)

        arguments = dict(params)

        if inspect.iscoroutinefunction(self.func):
            return await self.func(**arguments)

        return self.func(**arguments)
