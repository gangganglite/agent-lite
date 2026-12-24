import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from pydantic import BaseModel

from agentcore._utils._common import _generate_timestamp
from agentcore.agent._config import ContextConfig
from agentcore.agent._context import safe_boundaries, split_at
from agentcore.agent._structured_output_tool import GenerateStructuredOutputTool
from agentcore.exception import StructuredOutputError
from agentcore.event._event import (
    AgentEvent,
    ConfirmResult,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ModelDeltaEvent,
    ReplyEndEvent,
    ReplyInput,
    ReplyStartEvent,
    RequireUserConfirmEvent,
    ToolResultEndEvent,
    ToolResultDeltaEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentcore.message import (
    AssistantMsg,
    Msg,
    SystemMsg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentcore.message._base import MessageUsage
from agentcore.middleware._base import MiddlewareBase, ModelStream
from agentcore.model._base import ChatModelBase
from agentcore.model._model_response import ChatResponse, FinishedReason
from agentcore.permission import (
    PermissionBehavior,
    PermissionDecision,
    PermissionEngine,
)
from agentcore.state import AgentState, ReplyContext
from agentcore.tool import Toolkit, ToolChunk, ToolResponse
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
        context_config: ContextConfig | None = None,
        structured_output_max_attempts: int = 3,
    ) -> None:
        if max_iters < 1:
            raise ValueError("max_iters 必须大于 0")
        if structured_output_max_attempts < 1:
            raise ValueError("structured_output_max_attempts 必须大于 0")

        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = state or AgentState()
        self._engine = PermissionEngine(self.state.permission_context)
        self.context_config = context_config or ContextConfig()
        self._replying = False
        self.toolkit = toolkit if toolkit is not None else Toolkit()
        self.max_iters = max_iters
        self.structured_output_max_attempts = structured_output_max_attempts
        self.middlewares = list(middlewares or [])
        self._structured_tool: GenerateStructuredOutputTool | None = None

    async def reply(
        self,
        inputs: ReplyInput,
        structured_schema: type[BaseModel] | None = None,
    ) -> Msg:
        """沿用原来的非流式入口。"""
        async with aclosing(
            self._reply(
                inputs,
                stream=False,
                structured_schema=structured_schema,
            )
        ) as source:
            async for item in source:
                if isinstance(item, Msg):
                    return item
        raise RuntimeError("没有生成最终消息")

    async def reply_stream(
        self,
        inputs: ReplyInput,
        structured_schema: type[BaseModel] | None = None,
        yield_final_msg: bool = False,
    ) -> AsyncGenerator[AgentEvent | Msg]:
        """流式返回 Agent 执行过程中产生的事件。

        Args:
            inputs: 用户输入。
            yield_final_msg: 是否在最后返回完整的助手消息。

        Yields:
            AgentEvent: Agent 执行过程中产生的事件。
            Msg: 最终完整回复，仅在 yield_final_msg=True 时返回。
        """

        async with aclosing(
            self._reply(
                inputs,
                stream=True,
                structured_schema=structured_schema,
            )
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
                agent=self,
                input_kwargs=params,
                next_handler=next_handler,
            )

        return dispatch(0, kwargs)

    async def _check_incoming_event(self, inputs: ReplyInput) -> bool:
        """校验完成前不修改任何会话状态。"""
        pending = self.state.get_awaiting_tool_calls(self.name)
        if isinstance(inputs, (str, Msg)) or isinstance(inputs, list):
            if pending:
                raise ValueError("请先确认或中断当前回复")
            current = self.state.get_reply_message(self.name)
            if current is not None and current.finished_reason is None:
                raise ValueError("发现未正常结束的执行记录，请先核对工具结果")
            if isinstance(inputs, list):
                if not inputs:
                    raise ValueError("消息列表不能为空")
                if not all(isinstance(message, Msg) for message in inputs):
                    raise TypeError("消息列表中的元素必须是 Msg")
            return False
        if not isinstance(inputs, (UserConfirmResultEvent, UserInterruptEvent)):
            raise TypeError("请输入字符串或用户确认、中断事件")
        if not pending or inputs.reply_id != self.state.reply_id:
            raise ValueError("回复 ID 不匹配或确认已失效")
        if isinstance(inputs, UserInterruptEvent):
            return True
        if len(inputs.confirm_results) != 1 or len(pending) != 1:
            raise ValueError("串行模式下每次只处理一个确认")
        if self.state.get_unfinished_tool_calls(self.name)[0].id != pending[0].id:
            raise ValueError("工具执行顺序与串行暂停记录不匹配")
        result = inputs.confirm_results[0]
        if not isinstance(result, ConfirmResult) or type(result.confirmed) is not bool:
            raise ValueError("确认结果无效")
        sent, stored = result.tool_call, pending[0]
        if (sent.id, sent.name, sent.input) != (stored.id, stored.name, stored.input):
            raise ValueError("工具 ID、名称或参数与待确认记录不一致")
        return True

    def _handle_incoming_event(self, event: UserConfirmResultEvent) -> bool:
        """仅应用本次选择，实际执行仍使用 AgentState 中的原始参数。"""
        call = self.state.get_awaiting_tool_calls(self.name)[0]
        approved = event.confirm_results[0].confirmed
        if approved:
            call.state = ToolCallState.ALLOWED
        return approved

    async def _check_permission(self, call: ToolCallBlock) -> PermissionDecision:
        tool = await self.toolkit.get_tool(call.name)
        if tool is None:
            raise ValueError("工具未注册")
        arguments = json.loads(call.input)
        if not isinstance(arguments, dict):
            raise TypeError("请输入 JSON 对象")
        decision = await self._engine.check_permission(tool, arguments)
        if (
            call.state == ToolCallState.ALLOWED
            and decision.behavior == PermissionBehavior.ASK
        ):
            return PermissionDecision(PermissionBehavior.ALLOW, "本次已确认")
        return decision

    def _record_result(
        self,
        call: ToolCallBlock,
        result: ToolResultBlock,
    ) -> ToolResultEndEvent:
        call.state = ToolCallState.FINISHED
        self.state.append_context(self.name, [result])
        return ToolResultEndEvent(
            self.state.reply_id,
            call.id,
            call.name,
            result.state == ToolResultState.SUCCESS,
            result.state,
        )

    def _close_unfinished_tool_calls(self) -> list[ToolResultEndEvent]:
        events = []
        for call in self.state.get_unfinished_tool_calls(self.name):
            events.append(
                self._record_result(
                    call,
                    ToolResultBlock(
                        id=call.id,
                        name=call.name,
                        output="本轮已中断，未确认的执行结果需人工核对",
                        state=ToolResultState.INTERRUPTED,
                    ),
                )
            )
        return events

    async def _reply(
        self,
        inputs: ReplyInput,
        *,
        stream: bool,
        structured_schema: type[BaseModel] | None = None,
    ) -> AsyncGenerator[AgentEvent | Msg]:
        if self._replying:
            raise RuntimeError("同一个 Agent 不能同时处理多个回复")
        resumed = await self._check_incoming_event(inputs)
        previous = self.state.model_copy()
        if not resumed:
            if isinstance(inputs, str):
                new_messages = [UserMsg(name="user", content=inputs)]
            elif isinstance(inputs, Msg):
                new_messages = [inputs]
            else:
                assert isinstance(inputs, list)
                new_messages = inputs
            self.state.context = [*previous.context, *new_messages]
            self.state.reply_context = ReplyContext()
            self._structured_tool = None
        if structured_schema is not None:
            await self._set_structured_tool(structured_schema)
        elif self.state.reply_context.structured_schema is not None and resumed:
            raise ValueError("恢复结构化输出时必须重新传入 structured_schema")
        reply_id = self.state.reply_id
        self._replying = True
        # 恢复后或有副作用的调用开始后，不能回滚成一个可再次批准的 ASKING。
        preserve = resumed
        settled = False
        declined = False

        def abort(reason: ReplyFinishedReason) -> None:
            if preserve:
                self._close_unfinished_tool_calls()
                msg = self._current_reply()
                msg.finished_at = _generate_timestamp()
                msg.finished_reason = reason
            else:
                self.state.context = previous.context
                self.state.summary = previous.summary
                self.state.reply_context = previous.reply_context

        try:
            if isinstance(inputs, UserInterruptEvent):
                events = self._close_unfinished_tool_calls()
                answer = self._current_reply()
                answer.finished_reason = ReplyFinishedReason.INTERRUPTED
                answer.content.append(TextBlock(text="用户已中断本轮任务。"))
                for event in events:
                    yield event
            elif isinstance(inputs, UserConfirmResultEvent):
                declined = not self._handle_incoming_event(inputs)
            else:
                yield ReplyStartEvent(reply_id, self.name, self.state.session_id)

            while not isinstance(inputs, UserInterruptEvent):
                # 恢复时先处理仍缺结果的调用。此处绝不先请求模型。
                calls = self.state.get_unfinished_tool_calls(self.name)
                if calls:
                    for call in calls:
                        if declined:
                            decision = PermissionDecision(
                                PermissionBehavior.DENY, "用户拒绝本次调用"
                            )
                            declined = False
                        else:
                            try:
                                decision = await self._check_permission(call)
                            except (TypeError, ValueError):
                                result = ToolResultBlock(
                                    id=call.id,
                                    name=call.name,
                                    state=ToolResultState.ERROR,
                                    output="工具执行失败（工具不存在或参数格式错误）",
                                )
                                yield self._record_result(call, result)
                                continue
                        if decision.behavior == PermissionBehavior.ASK:
                            call.state = ToolCallState.ASKING
                            # 消费端收到事件便可保存和关闭生成器。
                            settled = True
                            yield RequireUserConfirmEvent(reply_id, [call.model_copy()])
                            waiting = AssistantMsg(
                                name=self.name,
                                id=reply_id,
                                content="等待用户确认工具调用。",
                            )
                            waiting.finished_at = None
                            yield waiting
                            return
                        if decision.behavior == PermissionBehavior.ALLOW:
                            call.state = ToolCallState.ALLOWED
                            tool = await self.toolkit.get_tool(call.name)
                            if not tool or not tool.is_read_only:
                                preserve = True
                            yield ToolResultStartEvent(reply_id, call.id, call.name)
                            response = None
                            async for item in self._execute_tool_call(call):
                                if isinstance(item, ToolChunk):
                                    if not item.is_last:
                                        yield ToolResultDeltaEvent(
                                            reply_id,
                                            call.id,
                                            call.name,
                                            item,
                                        )
                                elif isinstance(item, ToolResponse):
                                    response = item
                            if response is None:
                                raise RuntimeError("工具没有返回完整结果")
                            result = ToolResultBlock(
                                id=call.id,
                                name=call.name,
                                output=response.get_text_content(),
                                state=response.state,
                            )
                        else:
                            result = ToolResultBlock(
                                id=call.id,
                                name=call.name,
                                state=ToolResultState.DENIED,
                                output=decision.message,
                            )
                        yield self._record_result(call, result)
                        if (
                            self._structured_tool is not None
                            and self.state.reply_context.structured_output is None
                            and self.state.reply_context.structured_attempts
                            >= self.structured_output_max_attempts
                        ):
                            raise StructuredOutputError(
                                "结构化输出校验失败，已超过最大尝试次数"
                            )
                    self.state.cur_iter += 1

                if self.state.reply_context.structured_output is not None:
                    answer = self._current_reply()
                    answer.structured_output = (
                        self.state.reply_context.structured_output.copy()
                    )
                    answer.content.append(
                        TextBlock(text="结构化输出生成成功。")
                    )
                    answer.finished_reason = ReplyFinishedReason.COMPLETED
                    break

                # 整批调用都已闭合，现在才能压缩并推理。
                rounds = self.state.cur_iter
                await self.compress_context()
                kwargs = await self._prepare_model_input()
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
                    # 压缩可能替换或清空当前助手消息，每次推理后重新获取。
                    answer = self._current_reply()
                    calls = self._append_model_response(
                        answer,
                        final,
                        at_limit=rounds >= self.max_iters,
                    )
                except Exception:
                    yield ModelCallEndEvent(reply_id, number, None)
                    raise

                usage = final.usage
                yield ModelCallEndEvent(
                    reply_id,
                    number,
                    final.finished_reason,
                    usage.input_tokens if usage else 0,
                    usage.output_tokens if usage else 0,
                )
                if not calls:
                    if self._structured_tool is not None:
                        self.state.reply_context.structured_attempts += 1
                        if (
                            self.state.reply_context.structured_attempts
                            >= self.structured_output_max_attempts
                        ):
                            raise StructuredOutputError(
                                "模型未调用结构化输出工具，已超过最大尝试次数"
                            )
                        answer.finished_reason = None
                        continue
                    if (
                        stream
                        and answer.finished_reason
                        == ReplyFinishedReason.EXCEED_MAX_ITERS
                    ):
                        notice = ChatResponse(
                            content=[answer.content[-1]], is_last=False
                        )
                        yield ModelDeltaEvent(reply_id, number, notice)
                    break

            if answer.finished_reason is None:
                raise RuntimeError("回复缺少结束原因")
            answer.finished_at = _generate_timestamp()
            settled = True
        except Exception:
            abort(ReplyFinishedReason.ERROR)
            settled = True
            yield ReplyEndEvent(
                reply_id, ReplyFinishedReason.ERROR, self.state.session_id
            )
            raise
        finally:
            self._replying = False
            if not settled:
                abort(ReplyFinishedReason.INTERRUPTED)

        yield ReplyEndEvent(reply_id, answer.finished_reason, self.state.session_id)
        yield answer

    def _current_reply(self) -> Msg:
        reply = self.state.get_reply_message(self.name)
        if reply is None:
            self.state.append_context(self.name, [])
            reply = self.state.get_reply_message(self.name)
            assert reply is not None
        return reply

    async def _set_structured_tool(
        self,
        structured_schema: type[BaseModel],
    ) -> None:
        if not isinstance(structured_schema, type) or not issubclass(
            structured_schema,
            BaseModel,
        ):
            raise TypeError("structured_schema 必须是 Pydantic BaseModel 子类")

        self._structured_tool = GenerateStructuredOutputTool(structured_schema)
        self.state.reply_context.structured_schema = (
            structured_schema.model_json_schema()
        )
        existing = await self.toolkit.get_tool(self._structured_tool.name)
        if existing is not None:
            if not getattr(existing, "is_internal", False):
                raise ValueError(
                    f"工具名称 {self._structured_tool.name} 已被业务工具占用"
                )
            await self.toolkit.remove_tool(self._structured_tool.name)
        await self.toolkit.add_tool(
            self._structured_tool,
            group="__internal__",
        )

    def _context_prefix(self) -> list[Msg]:
        messages = [SystemMsg(name="system", content=self._system_prompt)]
        if self.state.summary:
            messages.append(UserMsg(name="user", content=self.state.summary))
        return messages

    async def _prepare_model_input(self) -> dict[str, Any]:
        """摘要只注入请求，不重复追加到会话历史。"""
        return {
            "messages": [
                *self._context_prefix(),
                *(msg for msg in self.state.context if msg.content),
            ],
            "tools": await self.toolkit.get_tool_schemas(
                include_internal=self._structured_tool is not None,
            ),
        }

    async def _split_context_for_compression(
        self,
        to_reserved_tokens: float,
        tools: list[dict],
    ) -> tuple[list[Msg], list[Msg]]:
        """按 Msg 和 Block 切分，返回待摘要的前缀与要保留的后缀。"""
        history = self.state.context
        if self._replying and history and history[-1].role == "user":
            # 第一次推理前，保留本轮用户的原始问题。
            boundaries = safe_boundaries(history[:-1])
        else:
            boundaries = safe_boundaries(history)

        # 在安全边界中二分查找能放入预算的最长后缀。未完成的调用始终保留。
        prefix = self._context_prefix()
        left, right = 0, len(boundaries) - 1
        while left < right:
            mid = (left + right) // 2
            _, recent = split_at(history, boundaries[mid])
            tokens = await self.model.count_tokens([*prefix, *recent], tools)
            if tokens > to_reserved_tokens:
                left = mid + 1
            else:
                right = mid
        return split_at(history, boundaries[left])

    async def compress_context(
        self,
        context_config: ContextConfig | None = None,
    ) -> None:
        """按阈值检查上下文，可临时覆盖本次压缩配置。"""
        if not self.state.has_awaiting_tool_calls(self.name):
            await self._compress_context_impl(context_config)

    async def _compress_context_impl(
        self,
        context_config: ContextConfig | None = None,
    ) -> None:
        cfg = context_config or self.context_config
        size = self.model.context_size
        kwargs = await self._prepare_model_input()
        before = await self.model.count_tokens(**kwargs)
        if before < size * cfg.trigger_ratio:
            return

        system = kwargs["messages"][0]
        tools = kwargs["tools"]
        older, recent = await self._split_context_for_compression(
            size * cfg.reserve_ratio,
            tools,
        )
        if await self.model.count_tokens([system, *recent], tools) >= size:
            raise ValueError("系统提示、工具定义或必须保留的消息超过上下文容量")
        if not older:
            if before >= size:
                raise ValueError("没有可压缩的历史，请缩短输入或已有摘要")
            return

        summary, responses = await self._summarize_context(older, cfg)
        after = await self.model.count_tokens(
            [system, UserMsg("user", summary), *recent],
            tools,
        )
        if after >= size or after >= before:
            raise RuntimeError("摘要未有效缩短输入，保留原会话")

        # 校验通过后一次性替换。当前回复即使全部压入摘要，也要沿用 ID 和累计用量。
        current = self.state.get_reply_message(self.name)
        self.state.summary = summary
        self.state.context = recent
        if self._replying:
            if current is not None and self.state.get_reply_message(self.name) is None:
                self.state.context.append(current.model_copy(update={"content": []}))
            reply = self._current_reply()
            for response in responses:
                self._append_usage(reply, response)

    async def _summarize_context(
        self,
        older: list[Msg],
        cfg: ContextConfig,
    ) -> tuple[str, list[ChatResponse]]:
        """逐批合并历史。所有批次完成之前不修改 AgentState。"""
        prefix = self._context_prefix()
        instruction = UserMsg(name="user", content=cfg.compression_prompt)
        responses: list[ChatResponse] = []
        while True:
            batch, older = await self._take_summary_batch(prefix, older, instruction)
            # 不递归进入 ReAct 循环，不暴露业务工具或向用户发送摘要增量。
            result = await self.model(
                messages=[*prefix, *batch, instruction], tools=None
            )
            text = result.get_text_content().strip()
            if (
                not result.is_last
                or result.finished_reason != FinishedReason.COMPLETED
                or any(isinstance(b, ToolCallBlock) for b in result.content)
                or not text
            ):
                raise RuntimeError("未获得完整的文本摘要，保留原会话")
            responses.append(result)
            summary = "以下是历史摘要，请以最新的用户要求为准。\n" + text
            if not older:
                return summary, responses
            prefix = [prefix[0], UserMsg("user", summary)]

    async def _take_summary_batch(
        self,
        prefix: list[Msg],
        older: list[Msg],
        instruction: Msg,
    ) -> tuple[list[Msg], list[Msg]]:
        """历史过长时，选取能放入一次摘要请求的最长完整前缀。"""

        async def fits(batch: list[Msg]) -> bool:
            tokens = await self.model.count_tokens([*prefix, *batch, instruction], None)
            return tokens < self.model.context_size

        if await fits(older):
            return older, []

        boundaries = safe_boundaries(older)
        left, right = 0, len(boundaries) - 1
        while left < right:
            mid = (left + right + 1) // 2
            batch, _ = split_at(older, boundaries[mid])
            if await fits(batch):
                left = mid
            else:
                right = mid - 1
        if left == 0:
            raise ValueError(
                "单个内容块或整组工具调用无法放入摘要请求，请缩短输入或工具结果"
            )
        return split_at(older, boundaries[left])

    async def _execute_tool_call(self, call: ToolCallBlock):
        """转发工具增量结果，最终由 Agent 统一记录完整结果。"""
        try:
            async for item in self.toolkit.call_tool_stream(
                call,
                state=self.state,
            ):
                yield item
        except Exception as error:  # noqa: BLE001 - 业务工具错误统一转为结果
            yield ToolResponse(
                content=[
                    TextBlock(
                        text=f"工具执行失败（{type(error).__name__}）",
                    )
                ],
                state=ToolResultState.ERROR,
            )

    @staticmethod
    def _append_usage(answer: Msg, response: ChatResponse) -> None:
        usage = response.usage
        if usage is not None:
            answer.append_usage(
                MessageUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_input_tokens=usage.cache_input_tokens or 0,
                    cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
                )
            )

    def _append_model_response(
        self,
        answer: Msg,
        response: ChatResponse,
        *,
        at_limit: bool,
    ) -> list[ToolCallBlock]:
        """只从最新完整响应中提取调用。先判断是否允许执行，再写入历史。"""
        self._append_usage(answer, response)
        blocks = response.content
        calls = [b for b in blocks if isinstance(b, ToolCallBlock)]
        reason = response.finished_reason
        if reason != FinishedReason.COMPLETED:
            blocks = [b for b in blocks if not isinstance(b, ToolCallBlock)]
            calls = []

        if calls and at_limit:
            answer.content.extend(b for b in blocks if not isinstance(b, ToolCallBlock))
            answer.content.append(
                TextBlock(
                    text=f"已达到工具调用轮数上限（{self.max_iters}），本轮结束。",
                )
            )
            answer.finished_reason = ReplyFinishedReason.EXCEED_MAX_ITERS
            return []

        if not calls and not any(
            isinstance(b, TextBlock) and b.text.strip() for b in blocks
        ):
            raise ValueError("模型没有返回有效的回复内容")

        seen = self.state.reply_context.seen_tool_ids
        ids = {call.id for call in calls}
        if "" in ids or len(ids) != len(calls) or seen.intersection(ids):
            raise ValueError("本轮模型返回了空或重复的工具调用 ID")
        seen.update(ids)
        # 模型输出不携带授权，所有新调用必须重新判断权限。
        for call in calls:
            call.state = ToolCallState.PENDING
        answer.content.extend(blocks)
        if not calls:
            answer.finished_reason = {
                FinishedReason.LENGTH: ReplyFinishedReason.LENGTH,
                FinishedReason.INTERRUPTED: ReplyFinishedReason.INTERRUPTED,
            }.get(reason, ReplyFinishedReason.COMPLETED)
        return calls
