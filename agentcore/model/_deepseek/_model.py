import httpx2
from openai import AsyncOpenAI

from agentcore.credential import DeepSeekCredential
from agentcore.model._base import ChatModelBase


class DeepSeekChatModel(ChatModelBase):
    def __init__(
        self,
        credential: DeepSeekCredential,
        model: str,
        *,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        super().__init__(model)
        self.client = AsyncOpenAI(
            api_key=credential.api_key.get_secret_value(),
            base_url=credential.base_url,
            http_client=http_client,
        )

    async def _call_api(self, model_name: str, messages: list[dict[str, str]]) -> str:
        response = await self.client.chat.completions.create(
            model=model_name,
            messages=messages,
            stream=False,
        )
        if not response.choices or not response.choices[0].message.content:
            raise ValueError("DeepSeek 没有返回回复文本")
        return response.choices[0].message.content
