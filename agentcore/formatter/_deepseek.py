from typing import Any

from agentcore.message import (
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)

from ._base import FormatterBase
from ..message._base import _join_text_blocks


class DeepSeekChatFormatter(FormatterBase):

    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """将消息列表转换为 DeepSeek API 需要的消息格式。"""

        messages = []

        for msg in msgs:
            messages.extend(self._format_message(msg))

        return messages

    def _format_message(
        self,
        msg: Msg,
    ) -> list[dict[str, Any]]:
        """将一条框架消息转换为一条或多条模型消息。"""

        messages: list[dict[str, Any]] = []

        # 临时存储当前消息段中的不同类型的内容
        texts: list[TextBlock] = []
        thoughts: list[str] = []
        calls: list[dict[str, Any]] = []

        def flush() -> None:
            """将当前累积的内容转换为一条模型消息，并清空缓存。"""

            text = _join_text_blocks(texts)

            if text or thoughts or calls:

                item: dict[str, Any] = {
                    "role": msg.role,
                    "content": text or (None if calls else ""),
                }

                # DeepSeek 的助手消息需要携带推理内容
                if msg.role == "assistant":
                    item["reasoning_content"] = "\n".join(thoughts)

                # 添加工具调用
                if calls:
                    item["tool_calls"] = calls.copy()

                messages.append(item)

            # 清空当前消息段
            texts.clear()
            thoughts.clear()
            calls.clear()

        for block in msg.content:

            # 1. 文本内容
            if isinstance(block, TextBlock):
                texts.append(block)

            # 2. 思考内容
            elif isinstance(block, ThinkingBlock):
                thoughts.append(block.thinking)

            # 3. 工具调用
            elif isinstance(block, ToolCallBlock):
                calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": block.input,
                        },
                    }
                )

            # 4. 工具执行结果
            elif isinstance(block, ToolResultBlock):

                # 先将之前累积的内容生成消息
                flush()

                # 添加独立的工具结果消息
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.id,
                        "name": block.name,
                        "content": block.output,
                    }
                )

        # 5. 处理最后剩余的内容
        flush()

        return messages