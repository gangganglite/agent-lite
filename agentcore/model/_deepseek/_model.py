from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator
from datetime import datetime
from typing import Any

import httpx2
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletion, ChatCompletionMessageFunctionToolCall

from agentcore._utils._common import _generate_id
from agentcore.credential import DeepSeekCredential
from agentcore.formatter import DeepSeekChatFormatter, FormatterBase
from agentcore.message import (
    Msg,
    ResponseBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.model._model_usage import ChatUsage
from agentcore.model.utils import _chat_finish_reason, _iter_chat_choices


class DeepSeekChatModel(ChatModelBase):
    def __init__(
        self,
        credential: DeepSeekCredential,
        model: str,
        formatter: FormatterBase | None = None,
        *,
        context_size: int = 65536,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        super().__init__(model, context_size=context_size)
        self.client = AsyncOpenAI(
            api_key=credential.api_key.get_secret_value(),
            base_url=credential.base_url,
            http_client=http_client,
        )
        self.formatter = formatter or DeepSeekChatFormatter()

    async def _call_api(self, model_name: str, messages: list[Msg],tools: list[dict] | None = None) -> ChatResponse:
        start_datetime = datetime.now()
        kwargs = await self._build_request_kwargs(
            model_name=model_name,
            messages=messages,
            tools=tools,
            stream=False
        )
        response = await self.client.chat.completions.create(
            **kwargs
        )
        if not response.choices:
            raise ValueError("DeepSeek 没有返回回复")

        return self._parse_completion_response(start_datetime, response)

    async def _stream_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None
    ) -> AsyncIterator[ChatResponse]:
        """由具体模型实现流式调用。"""
        start_datetime = datetime.now()
        kwargs = await self._build_request_kwargs(
            model_name=model_name,
            messages=messages,
            tools=tools,
            stream=True
        )
        response = await self.client.chat.completions.create(
            **kwargs
        )
        async for chunk in self._parse_stream_response(
                start_datetime,
                response,
        ):
            yield chunk

    async def _build_request_kwargs(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """构建 DeepSeek API 请求参数。"""

        # 1. 格式化历史消息
        formatted_messages = await self.formatter.format(messages)

        # 2. 构建基础请求参数
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": formatted_messages,
            "stream": stream,
        }

        # 3. 添加工具描述
        if tools:
            kwargs["tools"] = tools

        # 4. 流式响应需要额外请求 Token 统计
        if stream:
            kwargs["stream_options"] = {
                "include_usage": True,
            }

        return kwargs

    def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: ChatCompletion,
    ) -> ChatResponse:
        choice = response.choices[0]
        content_blocks: list[ResponseBlock] = []

        reasoning = getattr(choice.message, "reasoning_content", None)

        if reasoning:
            content_blocks.append(
                ThinkingBlock(thinking=reasoning)
            )
        if choice.message.content:
            content_blocks.append(
                TextBlock(text=choice.message.content)
            )
        for tool_call in choice.message.tool_calls or []:
            # todo: openai官方还有自定义的工具的一种调用方式
            if isinstance(tool_call,ChatCompletionMessageFunctionToolCall):
                content_blocks.append(
                    ToolCallBlock(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        input=tool_call.function.arguments,
                    )
                )



        usage = None
        if response.usage:
            u = response.usage
            usage = ChatUsage(
                input_tokens=u.prompt_tokens or 0,
                output_tokens=u.completion_tokens or 0,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=getattr(
                    u,
                    "prompt_cache_hit_tokens",
                    0,
                )
                                   or 0,
            )

        resp_kwargs: dict[str, Any] = {
            "content": content_blocks,
            "is_last": True,
            "usage": usage,
            "finished_reason": _chat_finish_reason(
                response.choices
            ),
        }
        response_id = getattr(response, "id", None)
        if response_id:
            resp_kwargs["id"] = response_id

        return ChatResponse(**resp_kwargs)

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        response: AsyncStream,
    ) -> AsyncGenerator[ChatResponse]:
        usage = None
        response_id = None
        text_id = _generate_id()
        thinking_id = _generate_id()
        # The mapping from index to tool call id
        tool_call_mapping: dict = OrderedDict()
        has_output = False


        async with response as stream:
            async for chunk, choice in _iter_chat_choices(stream):
                # 1. 确定本次响应的 ID
                if response_id is None:
                    response_id = chunk.id or _generate_id()

                delta_res = ChatResponse(
                    id=response_id,
                    content=[],
                    is_last=False,
                )

                # 2. 解析 Token 消耗
                if chunk.usage is not None:
                    u = chunk.usage
                    usage = ChatUsage(
                        input_tokens=u.prompt_tokens or 0,
                        output_tokens=u.completion_tokens or 0,
                        time=(datetime.now() - start_datetime).total_seconds(),
                        cache_input_tokens=getattr(u,"prompt_cache_hit_tokens",0) or 0,
                    )

                if choice is None:
                    # DeepSeek emits a trailing usage-only chunk with no
                    # choices; forward it as an empty-content delta so the
                    # base class ``__call__`` can absorb ``usage`` into
                    # ``acc_res``. The empty delta itself is filtered out
                    # of the surfaced stream by ``_stream``.
                    if usage is not None:
                        delta_res.usage = usage
                        yield delta_res
                    continue

                # 4. 记录结束原因
                if choice.finish_reason is not None:
                    delta_res.finished_reason = _chat_finish_reason(
                        chunk.choices,
                    )

                delta = choice.delta

                # Thinking block
                if getattr(delta, "reasoning_content", None):
                    delta_res.append_thinking(
                        block_id=thinking_id,
                        thinking=delta.reasoning_content,
                    )

                # Text
                if getattr(delta, "content", None):
                    delta_res.append_text(
                        block_id=text_id,
                        text=delta.content,
                    )

                # Tool call
                for tool_call in getattr(delta, "tool_calls", None) or []:
                    index = tool_call.index
                    fn = getattr(tool_call, "function", None)
                    delta_name = getattr(fn, "name", None) if fn else None
                    delta_args = getattr(fn, "arguments", None) if fn else None

                    # Record the id and name in case following deltas
                    # don't provide them
                    if index not in tool_call_mapping:
                        tool_call_mapping[index] = (
                            tool_call.id,
                            delta_name or "unknown",
                        )

                    stored_id, stored_name = tool_call_mapping[index]

                    delta_res.append_tool_call(
                        block_id=tool_call.id or stored_id,
                        name=delta_name or stored_name,
                        input=delta_args or "",
                    )

                if (
                    delta_res.content
                    or usage
                    or delta_res.finished_reason != FinishedReason.COMPLETED
                ):
                    has_output = has_output or bool(delta_res.content)
                    delta_res.usage = usage
                    yield delta_res


