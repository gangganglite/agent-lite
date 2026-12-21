import json
from mailbox import Message
from typing import AsyncIterator, Any

from agentcore.message import (
    SystemMsg,
    UserMsg,
    Msg,
    AssistantMsg,
    ToolCallBlock,
    TextBlock, ToolResultBlock,
)
from agentcore.message._base import MessageUsage
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.model._model_usage import ChatUsage
from agentcore.state._state import AgentState
from agentcore.tool import Toolkit
from agentcore.types._reply import ReplyFinishedReason


class Agent:
    def __init__(self, name: str, system_prompt: str, model: ChatModelBase,toolkit: Toolkit | None = None) -> None:
        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = AgentState()
        self.toolkit = toolkit if toolkit is not None else Toolkit()


    async def reply(self, inputs: str) -> Msg:
        """每次调用只发送系统提示词和当前问题。"""
        # 1. 创建用户消息
        user_msg = UserMsg(
            name="user",
            content=inputs,
        )

        # 2. 组装模型输入
        model_input = await self._prepare_model_input(user_msg)

        # 3. 调用模型
        response = await self.model(**model_input)


        # 4. 保存上下文
        assistant_msg = self._save_to_context(user_msg, response)

        # 模型没有要求工具时，回复已经完成
        if not assistant_msg.get_tool_calls():
            return assistant_msg

        # 执行本轮所有工具调用，并保存 ToolResultBlock
        await self._execute_tool_calls(assistant_msg)

        # 第二次模型请求，用工具结果生成最终回复
        followup_input = await self._prepare_followup_model_input()
        final_response = await self.model(**followup_input)
        self._append_model_response(
            assistant_msg,
            final_response,
        )

        return assistant_msg

    async def reply_stream(self,inputs: str) -> AsyncIterator[ChatResponse]:
        user_msg = UserMsg(
            name="user",
            content=inputs,
        )

        model_input = await self._prepare_model_input(user_msg)
        assistant_msg = None

        async for response in self.model.stream(
                **model_input
        ):
            if response.is_last:
                assistant_msg = self._save_to_context(user_msg, response)
            else:
                yield response

        if assistant_msg is None:
            raise RuntimeError("模型流结束时没有生成完整响应")

            # 第一次响应没有工具调用，本轮结束
        if not assistant_msg.get_tool_calls():
            return

        await self._execute_tool_calls(assistant_msg)

        followup_input = await self._prepare_followup_model_input()

        # 第二次模型请求，将最终文字流式返回
        async for response in self.model.stream(**followup_input):
            if response.is_last:
                self._append_model_response(
                    assistant_msg,
                    response,
                )
            else:
                yield response


    async def _prepare_model_input(
            self,
            user_msg: Msg,
    ) -> dict[str, Any]:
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
        tools = await self.toolkit.get_tool_schemas()

        return {
            "messages": messages,
            "tools": tools,
        }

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
            content=content,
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

    async def _execute_tool_calls(
        self,
        assistant_msg: Msg,
    ) -> None:
        """执行当前助手消息中的工具调用，并将结果追加到消息。"""

        for tool_call in assistant_msg.get_tool_calls():
            try:
                arguments = json.loads(tool_call.input)

                if not isinstance(arguments, dict):
                    raise ValueError("工具参数必须是 JSON 对象")

                output = await self.toolkit.call_tool(
                    name=tool_call.name,
                    arguments=arguments,
                )

                if isinstance(output, str):
                    output_text = output
                else:
                    output_text = json.dumps(
                        output,
                        ensure_ascii=False,
                        default=str,
                    )

            except Exception as error:
                # 将执行错误作为工具结果交给模型，让模型有机会解释问题。
                output_text = (
                    f"工具执行失败：{type(error).__name__}: {error}"
                )

            assistant_msg.content.append(
                ToolResultBlock(
                    id=tool_call.id,
                    name=tool_call.name,
                    output=output_text,
                )
            )

    async def _prepare_followup_model_input(self) -> dict[str, Any]:
        """使用已保存的工具调用和结果准备下一次模型请求。"""

        messages = [
            SystemMsg(
                name="system",
                content=self._system_prompt,
            ),
            *self.state.context,
        ]

        return {
            "messages": messages,
            "tools": await self.toolkit.get_tool_schemas(),
        }

    def _append_model_response(
        self,
        assistant_msg: Msg,
        response: ChatResponse,
    ) -> None:
        """将后续模型响应合并到当前助手消息。"""

        if any(
                isinstance(block, ToolCallBlock)
                        for block in response.content
        ):
            raise RuntimeError(
                "当前版本只支持一轮工具调用，模型再次请求工具。"
            )

        has_text = any(
            isinstance(block, TextBlock) and block.text.strip()
            for block in response.content
        )

        if not has_text:
            raise ValueError("工具执行后，模型没有返回有效的文本回复")

        assistant_msg.content.extend(response.content)

        if response.finished_reason == FinishedReason.LENGTH:
            assistant_msg.finished_reason = ReplyFinishedReason.LENGTH
        elif response.finished_reason == FinishedReason.INTERRUPTED:
            assistant_msg.finished_reason = ReplyFinishedReason.INTERRUPTED
        else:
            assistant_msg.finished_reason = ReplyFinishedReason.COMPLETED

        if response.usage is not None:
            assistant_msg.append_usage(
                MessageUsage(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    cache_input_tokens=(
                        response.usage.cache_input_tokens or 0
                    ),
                    cache_creation_input_tokens=(
                        response.usage.cache_creation_input_tokens or 0
                    ),
                )
            )

