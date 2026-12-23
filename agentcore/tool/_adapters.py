import inspect
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from agentcore.permission import PermissionContext, PermissionDecision
from agentcore.tool._base import ToolBase, ToolMiddlewareBase
from agentcore.tool._utils import _create_params_model


class FunctionTool(ToolBase):
    def __init__(
        self,
        func: Callable,
        name: str | None = None,
        description: str | None = None,
        *,
        input_schema: dict[str, Any] | type[BaseModel] | None = None,
        is_read_only: bool = False,
        is_concurrency_safe: bool = True,
        timeout: float | None = None,
        permission: PermissionDecision | None = None,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ):
        super().__init__(middlewares=middlewares)
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        self.func = func
        self.is_read_only = is_read_only
        self.is_concurrency_safe = is_concurrency_safe
        self.timeout = timeout
        self._permission = permission

        self.name = name or func.__name__

        self.description = description or inspect.getdoc(func) or ""

        if input_schema is None:
            self.params_model = _create_params_model(func)
            self.input_schema = self.params_model.model_json_schema()
        elif isinstance(input_schema, type) and issubclass(input_schema, BaseModel):
            self.params_model = input_schema
            self.input_schema = input_schema.model_json_schema()
        else:
            self.params_model = None
            self.input_schema = input_schema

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
        if self.params_model is not None:
            params = self.params_model.model_validate(kwargs)
            arguments = dict(params)
        else:
            arguments = kwargs

        if inspect.iscoroutinefunction(self.func):
            return await self.func(**arguments)

        return self.func(**arguments)
