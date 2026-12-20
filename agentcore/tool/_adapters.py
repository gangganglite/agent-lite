import inspect
from typing import Callable, Any

from agentcore.tool._base import ToolBase
from agentcore.tool._utils import _create_params_model


class FunctionTool(ToolBase):

    def __init__(
        self,
        func: Callable,
        name: str | None = None,
        description: str | None = None,
    ):
        self.func = func

        self.name = name or func.__name__

        self.description = (
            description
            or inspect.getdoc(func)
            or ""
        )

        self.params_model = _create_params_model(func)

        self.input_schema = (
            self.params_model.model_json_schema()
        )

    async def call(self, **kwargs: Any) -> Any:
        params = self.params_model.model_validate(kwargs)

        arguments = dict(params)

        if inspect.iscoroutinefunction(self.func):
            return await self.func(**arguments)

        return self.func(**arguments)