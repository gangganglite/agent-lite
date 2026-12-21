from mailbox import Message
from typing import AsyncIterator

from agentcore.message import (
    SystemMsg,
    UserMsg,
    Msg,
    AssistantMsg,
    ToolCallBlock,
    TextBlock,
)
from agentcore.message._base import MessageUsage
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.model._model_usage import ChatUsage
from agentcore.state._state import AgentState
from agentcore.types._reply import ReplyFinishedReason


class Agent:
    def __init__(self, name: str, system_prompt: str, model: ChatModelBase) -> None:
        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = AgentState()


    async def reply(self, inputs: str) -> Msg:
        """每次调用只发送系统提示词和当前问题。"""
        # 1. 创建用户消息
        user_msg = UserMsg(
            name="user",
            content=inputs,
        )

        # 2. 组装模型输入
        messages = self._prepare_model_input(user_msg)

        # 3. 调用模型
        response = await self.model(messages=messages)

        # 4. 保存上下文
        res = self._save_to_context(user_msg, response)
        return res

    async def reply_stream(self,inputs: str) -> AsyncIterator[ChatResponse]:
        user_msg = UserMsg(
            name="user",
            content=inputs,
        )

        messages = self._prepare_model_input(user_msg)

        async for response in self.model.stream(
                messages=messages,
        ):
            if response.is_last:
                self._save_to_context(user_msg, response)
            else:
                yield response

    def _prepare_model_input(
            self,
            user_msg: Msg,
    ) -> list[Msg]:
        '''
        把系统提示词放到state的完整上下文中（索引0的位置），并且把用户最新输入，放到最后
        :param user_msg:
        :return:
        '''
        messages = [
            SystemMsg(
                name="system",
                content=self._system_prompt,
            )
        ]

        messages.extend(self.state.context)

        messages.append(user_msg)

        return messages





    def _save_to_context(
            self,
            user_msg: Msg,
            response: ChatResponse,
    ) -> Msg:

        # 1. 获取模型响应内容
        content = response.content
        # 2. 处理结束原因
        if response.finished_reason == FinishedReason.LENGTH:
            finished_reason = ReplyFinishedReason.LENGTH

            content = [
                block
                for block in content
                if not isinstance(block, ToolCallBlock)
            ]

        elif response.finished_reason == FinishedReason.INTERRUPTED:
            finished_reason = ReplyFinishedReason.INTERRUPTED

        else:
            finished_reason = ReplyFinishedReason.COMPLETED


        # 3. 判断是否存在有效回复
        has_text = any(
            isinstance(block, TextBlock)
            and block.text.strip()
                for block in content
        )

        has_tool_call = any(
            isinstance(block, ToolCallBlock)
                for block in content
        )

        if not has_text and not has_tool_call:
            raise ValueError("模型没有返回有效的回复内容")


        #todo: 为什么成对保存消息?这样当模型失败的时候，不会导致出现多个user消息的情况
        # 但是在使用codex的过程中，如果用户消息的某次响应失败后，用户发继续时可以知道之前的消息的
        # 所以这块的实现待调整
        assistant_msg = AssistantMsg(
            name=self.name,
            content=response.content,
            finished_reason=finished_reason,
        )
        self.state.append_context(user_msg)
        self.state.append_context(assistant_msg)
        # 5. 统计 Token
        usage = response.usage
        msg_usage = (
            MessageUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_input_tokens=usage.cache_input_tokens or 0,
                cache_creation_input_tokens=(
                        usage.cache_creation_input_tokens or 0
                ),
            )
            if usage is not None
            else None
        )
        if msg_usage is not None:
            reply = self.state.get_reply_message(self.name)
            assert reply is not None
            reply.append_usage(msg_usage)


        return assistant_msg