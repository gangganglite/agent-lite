from datetime import datetime
from typing import Any, AsyncIterator, AsyncGenerator

import httpx2
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletion

from agentcore._utils._common import _generate_id
from agentcore.credential import DeepSeekCredential
from agentcore.formatter import FormatterBase, DeepSeekChatFormatter
from agentcore.message import Msg
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse
from agentcore.model._model_usage import ChatUsage
from agentcore.model.utils import _chat_finish_reason


class DeepSeekChatModel(ChatModelBase):
    def __init__(
        self,
        credential: DeepSeekCredential,
        model: str,
        formatter: FormatterBase | None = None,
        *,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        super().__init__(model)
        self.client = AsyncOpenAI(
            api_key=credential.api_key.get_secret_value(),
            base_url=credential.base_url,
            http_client=http_client,
        )
        self.formatter = formatter or DeepSeekChatFormatter()


    async def _call_api(self, model_name: str, messages: list[Msg]) -> ChatResponse:
        start_datetime = datetime.now()
        formatted_messages = await self.formatter.format(messages)
        response = await self.client.chat.completions.create(
            model=model_name,
            messages=formatted_messages,
            stream=False,
        )
        if not response.choices or not response.choices[0].message.content:
            raise ValueError("DeepSeek 没有返回回复文本")

        return self._parse_completion_response(start_datetime,response)


    async def _stream_api(
            self,
            model_name: str,
            messages: list[Msg],
    ) -> AsyncIterator[ChatResponse]:
        """由具体模型实现流式调用。"""
        start_datetime = datetime.now()
        formatted_messages = await self.formatter.format(messages)
        response = await self.client.chat.completions.create(
            model=model_name,
            messages=formatted_messages,
            stream=True,
            stream_options={
                "include_usage": True,
            },
        )
        async for chunk in self._parse_stream_response(
                start_datetime,
                response,
        ):
            yield chunk

    def _parse_completion_response(
            self,
            start_datetime: datetime,
            response: ChatCompletion,
    ) -> ChatResponse:
        choice = response.choices[0]
        content = choice.message.content or ""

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
            "finished_reason": _chat_finish_reason(response.choices),
            "content": content,
            "is_last": True,
            "usage": usage,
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
        finished_reason = None

        async with response as stream:
            async for chunk in stream:
                # 1. 确定本次响应的 ID
                if response_id is None:
                    response_id = chunk.id or _generate_id()

                # 2. 解析 Token 消耗
                if chunk.usage is not None:
                    u = chunk.usage
                    usage = ChatUsage(
                        input_tokens=u.prompt_tokens or 0,
                        output_tokens=u.completion_tokens or 0,
                        time=(
                                datetime.now() - start_datetime
                        ).total_seconds(),
                        cache_input_tokens=getattr(
                            u,
                            "prompt_cache_hit_tokens",
                            0,
                        ) or 0,
                    )

                # 3. 跳过没有候选内容的响应
                if not chunk.choices or finished_reason is not None:
                    continue

                choice = chunk.choices[0]

                # 4. 记录结束原因
                if choice.finish_reason is not None:
                    finished_reason = _chat_finish_reason(
                        chunk.choices
                    )

                # 5. 返回增量文本
                if choice.delta.content:
                    yield ChatResponse(
                        id=response_id,
                        content=choice.delta.content,
                        is_last=False,
                    )
            # 6. 检查流是否正常结束
            if finished_reason is None or response_id is None:
                raise EOFError("DeepSeek 流在收到 finish_reason 前中断")

            # 7. 将统计信息和结束原因传递给父类
            yield ChatResponse(
                id=response_id,
                content="",
                is_last=False,
                usage=usage,
                finished_reason=finished_reason,
            )
