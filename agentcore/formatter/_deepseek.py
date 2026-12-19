from agentcore.message import Msg

from ._base import FormatterBase


class DeepSeekChatFormatter(FormatterBase):
    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, str]]:
        return [
            {
                "role": msg.role,
                "content": msg.get_text_content(),
            }
            for msg in msgs
        ]