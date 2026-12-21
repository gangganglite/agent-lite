import logging
from contextlib import aclosing
from time import perf_counter
from typing import Any

from agentcore.middleware._base import MiddlewareBase, NextHandler, ModelStream


class TimingMiddleware(MiddlewareBase):
    async def on_model_call(
        self,
        agent: "Agent",
        input_kwargs: dict[str, Any],
        next_handler: NextHandler,
    ) -> ModelStream:
        # 只统计等上游返回数据的时间，排除 CLI 打印、工具执行等耗时。
        elapsed = 0.0
        try:
            async with aclosing(next_handler()) as source:
                while True:
                    start = perf_counter()
                    try:
                        chunk = await anext(source)
                    except StopAsyncIteration:
                        break
                    finally:
                        elapsed += perf_counter() - start
                    yield chunk
        finally:
            logging.getLogger(__name__).info(
                "模型 %s 本次调用耗时 %.3f 秒", agent.model.model, elapsed,
            )