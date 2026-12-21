import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from time import perf_counter
from typing import TYPE_CHECKING, Any

from agentcore.model._model_response import ChatResponse

if TYPE_CHECKING:
    from agentcore.agent._agent import Agent

ModelStream = AsyncGenerator[ChatResponse, None]
NextHandler = Callable[..., ModelStream]
class MiddlewareBase:
    async def on_model_call(
        self,
        agent: "Agent",
        input_kwargs: dict[str, Any],
        next_handler: NextHandler,
    ) -> ModelStream:
        async with aclosing(next_handler()) as source:
            async for chunk in source:
                yield chunk