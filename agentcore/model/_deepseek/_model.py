from datetime import datetime
from typing import Any

import httpx2
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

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