from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from typing import Any

from agentcore.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)


class ToolMiddlewareBase(ABC):
    """工具调用中间件。"""

    async def on_tool_call(
        self,
        tool: "ToolBase",
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncIterator[Any]],
    ) -> AsyncIterator[Any]:
        async for chunk in next_handler(**input_kwargs):
            yield chunk


class ToolBase(ABC):
    """工具抽象基类。"""

    name: str

    description: str

    input_schema: dict[str, Any]

    is_read_only: bool = False
    is_concurrency_safe: bool = True
    timeout: float | None = None
    is_state_injected: bool = False
    is_internal: bool = False

    def __init__(
        self,
        *,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        self._middlewares = list(middlewares or [])

    async def check_read_only(self, tool_input: dict[str, Any]) -> bool:
        """Return whether this particular invocation is read-only."""
        return self.is_read_only

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Return the tool's own permission decision.

        Custom tools require confirmation by default.  A tool can override
        this method when it has input-sensitive permission rules.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="此工具需要人工确认",
        )

    @abstractmethod
    async def call(
        self,
        **kwargs: Any,
    ) -> Any:
        """执行工具。"""

    async def __call__(self, **kwargs: Any) -> AsyncIterator[Any]:
        """执行工具并经过工具中间件。"""
        from agentcore.tool._response import iterate_tool_output

        async def terminal(**params: Any) -> AsyncIterator[Any]:
            result = self.call(**params)
            if hasattr(result, "__await__"):
                result = await result
            async for chunk in iterate_tool_output(result):
                yield chunk

        async def dispatch(
            index: int,
            params: dict[str, Any],
        ) -> AsyncIterator[Any]:
            middlewares = getattr(self, "_middlewares", [])
            if index == len(middlewares):
                async for chunk in terminal(**params):
                    yield chunk
                return

            middleware = middlewares[index]

            async def next_handler(**changes: Any) -> AsyncIterator[Any]:
                async for chunk in dispatch(index + 1, {**params, **changes}):
                    yield chunk

            async for chunk in middleware.on_tool_call(
                tool=self,
                input_kwargs=params,
                next_handler=next_handler,
            ):
                yield chunk

        async for chunk in dispatch(0, kwargs):
            yield chunk

    def get_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }
