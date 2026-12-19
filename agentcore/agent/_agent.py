from agentcore.message import SystemMsg, UserMsg
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse


class Agent:
    def __init__(self, name: str, system_prompt: str, model: ChatModelBase) -> None:
        self.name = name
        self._system_prompt = system_prompt
        self.model = model

    async def reply(self, inputs: str) -> ChatResponse:
        """每次调用只发送系统提示词和当前问题。"""
        messages = [
            SystemMsg(
                name="system",
                content=self._system_prompt,
            ),
            UserMsg(
                name="user",
                content=inputs,
            ),
        ]

        return await self.model(messages=messages)
