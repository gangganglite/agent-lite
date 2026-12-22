import json
from contextlib import aclosing
from typing import AsyncIterator, Any, AsyncGenerator

from agentcore._utils._common import _generate_id, _generate_timestamp
from agentcore.event._event import (
    AgentEvent,
    ReplyStartEvent,
    ModelCallStartEvent,
    ModelDeltaEvent,
    ModelCallEndEvent,
    ToolResultStartEvent,
    ToolResultEndEvent,
    ReplyEndEvent,
)
from agentcore.message import (
    SystemMsg,
    UserMsg,
    Msg,
    AssistantMsg,
    ToolCallBlock,
    TextBlock, ToolResultBlock,
)
from agentcore.message._base import MessageUsage
from agentcore.middleware._base import ModelStream, MiddlewareBase
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.state._state import AgentState, ReplyContext
from agentcore.tool import Toolkit
from agentcore.types._reply import ReplyFinishedReason


class Agent:
    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: ChatModelBase,
        toolkit: Toolkit | None = None,
        max_iters: int = 5,
        middlewares: list[MiddlewareBase] | None = None,
        state: AgentState | None = None,
    ) -> None:
        if max_iters < 1:
            raise ValueError("max_iters 必须大于 0")

        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = state or AgentState()
        self.toolkit = toolkit if toolkit is not None else Toolkit()
        self.max_iters = max_iters
        self.middlewares = list(middlewares or [])


    async def reply(self, inputs: str) -> Msg:
        """沿用原来的非流式入口。"""
        async with aclosing(self._reply(inputs, stream=False)) as source:
            async for item in source:
                if isinstance(item, Msg):
                    return item
        raise RuntimeError("没有生成最终消息")

    async def reply_stream(
        self,
        inputs: str,
        yield_final_msg: bool = False,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """流式返回 Agent 执行过程中产生的事件。

        Args:
            inputs: 用户输入。
            yield_final_msg: 是否在最后返回完整的助手消息。

        Yields:
            AgentEvent: Agent 执行过程中产生的事件。
            Msg: 最终完整回复，仅在 yield_final_msg=True 时返回。
        """

        async with aclosing(
                self._reply(inputs, stream=True)
        ) as source:

            async for item in source:

                # 默认不返回最终的 Msg
                if isinstance(item, Msg) and not yield_final_msg:
                    continue

                yield item

    def _call_model(self, *, stream: bool, **kwargs: Any) -> ModelStream:
        """
        1. 两种模式统一成可迭代的流。非流式只产生一条完整响应。
        2. dispatch给最终的模型调用逐层添加中间件
        """
        async def invoke(**params: Any) -> ModelStream:
            if stream:
                async for chunk in self.model.stream(**params):
                    yield chunk
            else:
                yield await self.model(**params)

        def dispatch(index: int, params: dict[str, Any]) -> ModelStream:
            if index == len(self.middlewares):
                return invoke(**params)

            def next_handler(**changes: Any) -> ModelStream:
                return dispatch(index + 1, {**params, **changes})

            return self.middlewares[index].on_model_call(
                agent=self, input_kwargs=params, next_handler=next_handler,
            )

        return dispatch(0, kwargs)


    async def _reply(
        self, inputs: str, *, stream: bool,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        # 每次回复的时候，清空 回复的信息的上下文（因为state对象可能被多次使用？）
        self.state.reply_context = ReplyContext()
        user = UserMsg(name="user", content=inputs)
        reply_id = self.state.reply_id
        answer = AssistantMsg(name=self.name, id=reply_id, content=[])
        answer.finished_at = None
        yield ReplyStartEvent(
            session_id=self.state.session_id,
            reply_id=self.state.reply_id,
            name=self.name,
        )

        try:
            # 一轮是一批工具。上限用完后仍允许一次模型请求生成最终文字。
            for rounds in range(self.max_iters + 1):
                kwargs = await self._prepare_model_input(user, answer)
                number = rounds + 1
                yield ModelCallStartEvent(reply_id, number, self.model.model)

                final = None
                try:
                    async with aclosing(
                            self._call_model(stream=stream, **kwargs)
                    ) as source:
                        async for chunk in source:
                            if final is not None:
                                raise RuntimeError("完整响应后又收到了其他数据")
                            if chunk.is_last:
                                final = chunk
                            else:
                                yield ModelDeltaEvent(reply_id, number, chunk)
                    if final is None:
                        raise RuntimeError("模型流缺少完整响应")
                except Exception:
                    yield ModelCallEndEvent(reply_id, number, None)
                    raise

                usage = final.usage
                yield ModelCallEndEvent(
                    reply_id, number, final.finished_reason,
                    usage.input_tokens if usage else 0,
                    usage.output_tokens if usage else 0,
                )
                calls = self._append_model_response(
                    answer, final, at_limit=rounds == self.max_iters,
                )
                if not calls:
                    if stream and answer.finished_reason == ReplyFinishedReason.EXCEED_MAX_ITERS:
                        notice = ChatResponse(
                            content=[answer.content[-1]],
                            is_last=False
                        )
                        yield ModelDeltaEvent(reply_id, number, notice)
                    break

                for call in calls:
                    yield ToolResultStartEvent(reply_id, call.id, call.name)
                    result, success = await self._execute_tool_call(call)
                    answer.content.append(result)
                    yield ToolResultEndEvent(reply_id, call.id, call.name, success)
                self.state.cur_iter += 1

        except Exception:
            yield ReplyStartEvent(
                session_id=self.state.session_id,
                reply_id=self.state.reply_id,
                name=self.name,
            )
            raise

        # 整轮成功后再提交上下文，避免中途中断留下无结果的工具调用。
        answer.finished_at = _generate_timestamp()
        self.state.context.append(user)
        self.state.append_context(
            name=self.name,
            blocks=answer.content
        )
        reply = self.state.get_reply_message(self.name)
        assert reply is not None

        reply.created_at = answer.created_at
        reply.finished_at = _generate_timestamp()
        reply.finished_reason = answer.finished_reason
        reply.usage = answer.usage


    async def _prepare_model_input(self, user: Msg, answer: Msg) -> dict[str, Any]:
        '''
        把系统提示词放到state的完整上下文中（索引0的位置），并且把用户最新输入，放到最后
        :param user_msg:
        :return:
        '''
        messages = [
            SystemMsg(name="system", content=self._system_prompt),
            *self.state.context,
            user,
        ]
        if answer.content:
            messages.append(answer)
        return {
            "messages": messages,
            "tools": await self.toolkit.get_tool_schemas()
        }


    async def _execute_tool_call(self, call: ToolCallBlock) -> tuple[ToolResultBlock, bool]:
        """每次只执行一个已经拼接完整的调用。错误也有对应的结果。"""
        try:
            arguments = json.loads(call.input)
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须是 JSON 对象")
            output = await self.toolkit.call_tool(name=call.name, arguments=arguments)
            text = output if isinstance(output, str) else json.dumps(
                output, ensure_ascii=False, default=str,
            )
            success = True
        except Exception as error:
            text = f"工具执行失败（{type(error).__name__}）"
            success = False
        return ToolResultBlock(id=call.id, name=call.name, output=text), success


    def _append_model_response(
        self, answer: Msg, response: ChatResponse, *, at_limit: bool,
    ) -> list[ToolCallBlock]:
        """只从最新完整响应中提取调用。先判断是否允许执行，再写入历史。"""
        usage = response.usage
        if usage is not None:
            answer.append_usage(MessageUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_input_tokens=usage.cache_input_tokens or 0,
                cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            ))

        blocks = response.content
        calls = [b for b in blocks if isinstance(b, ToolCallBlock)]
        reason = response.finished_reason
        if reason != FinishedReason.COMPLETED:
            blocks = [b for b in blocks if not isinstance(b, ToolCallBlock)]
            calls = []

        if calls and at_limit:
            answer.content.extend(b for b in blocks if not isinstance(b, ToolCallBlock))
            answer.content.append(TextBlock(
                text=f"已达到工具调用轮数上限（{self.max_iters}），本轮结束。",
            ))
            answer.finished_reason = ReplyFinishedReason.EXCEED_MAX_ITERS
            return []

        if not calls and not any(isinstance(b, TextBlock) and b.text.strip() for b in blocks):
            raise ValueError("模型没有返回有效的回复内容")

        answer.content.extend(blocks)
        if not calls:
            answer.finished_reason = {
                FinishedReason.LENGTH: ReplyFinishedReason.LENGTH,
                FinishedReason.INTERRUPTED: ReplyFinishedReason.INTERRUPTED,
            }.get(reason, ReplyFinishedReason.COMPLETED)
        return calls
