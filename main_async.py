import asyncio
import logging
import os
from collections.abc import Awaitable, Callable

import dotenv
import httpx2
from openai import APIError
from pydantic import SecretStr

from agentcore.agent import Agent, ContextConfig
from agentcore.app.storage import FileStorage
from agentcore.credential import DeepSeekCredential
from agentcore.event import (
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
from agentcore.message import Msg, ToolResultState
from agentcore.middleware._timing import TimingMiddleware
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.state import AgentState
from agentcore.tool import FunctionTool, Toolkit


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b


def read_input(agent: Agent) -> ReplyInput | None:
    pending = agent.state.get_awaiting_tool_calls(agent.name)
    if not pending:
        current = agent.state.get_reply_message(agent.name)
        if current and current.finished_reason is None:
            print("上次在工具执行期间异常退出，请先人工核对结果，程序不会重放调用。")
            return None
        question = input("我：").strip()
        return None if question.lower() in {"exit", "quit"} else question

    call = pending[0]
    print(f"待确认工具 {call.name!r}，参数 {call.input!r}")
    while True:
        choice = (
            input("y 同意 / n 拒绝 / cancel 中断整轮 / exit 保存后退出：")
            .strip()
            .lower()
        )
        if choice in {"exit", "quit"}:
            return None
        if choice == "cancel":
            return UserInterruptEvent(reply_id=agent.state.reply_id)
        if choice in {"y", "n"}:
            return UserConfirmResultEvent(
                reply_id=agent.state.reply_id,
                confirm_results=[
                    ConfirmResult(confirmed=choice == "y", tool_call=call.model_copy())
                ],
            )


async def print_stream(
    agent: Agent,
    question: ReplyInput,
    save: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """实时展示事件，正文只打印增量，最终消息只用于汇总用量。"""
    last_text = ""

    def finish_text() -> None:
        nonlocal last_text
        if last_text and not last_text.endswith("\n"):
            print()
        last_text = ""

    # 计时日志会早于 ModelCallEndEvent 到达，先结束正在输出的正文行。
    class TimingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            finish_text()
            print(f"[计时] {record.getMessage()}", flush=True)

    logger = logging.getLogger(TimingMiddleware.__module__)
    handler = TimingHandler()
    old_level, old_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        async for item in agent.reply_stream(question, yield_final_msg=True):
            if isinstance(item, ModelDeltaEvent):
                text = item.chunk.get_text_content()
                if text:
                    if not last_text:
                        print(f"{agent.name}：", end="")
                    print(text, end="", flush=True)
                    last_text = text
                continue

            finish_text()

            # 在控制权返回 Agent 执行工具之前落盘，保存失败则不得继续。
            if save and isinstance(
                item,
                (RequireUserConfirmEvent, ToolResultStartEvent, ToolResultEndEvent),
            ):
                await save()
            if isinstance(item, RequireUserConfirmEvent):
                print("[等候确认] 可以退出，下次启动后继续。")
            elif isinstance(item, ReplyStartEvent):
                print(f"[回复开始] {item.name}", flush=True)
            elif isinstance(item, ModelCallStartEvent):
                print(f"[模型开始 #{item.call_no}] {item.model_name}", flush=True)
            elif isinstance(item, ModelCallEndEvent):
                tokens = ""
                if item.input_tokens or item.output_tokens:
                    tokens = f" | 输入 {item.input_tokens} | 输出 {item.output_tokens}"
                print(
                    f"[模型结束 #{item.call_no}] {item.finished_reason or '请求失败'}{tokens}",
                    flush=True,
                )
            elif isinstance(item, ToolResultStartEvent):
                print(
                    f"[工具开始] 调用工具 {item.tool_call_name}，正在执行……", flush=True
                )
            elif isinstance(item, ToolResultDeltaEvent):
                text = "".join(block.text for block in item.chunk.content)
                if text:
                    print(
                        f"[工具增量] {item.tool_call_name}：{text}",
                        flush=True,
                    )
            elif isinstance(item, ToolResultEndEvent):
                status = {
                    ToolResultState.DENIED: "被拒绝",
                    ToolResultState.INTERRUPTED: "已中断",
                }.get(item.state, "成功" if item.success else "失败")
                print(f"[工具结束] {item.tool_call_name} 执行{status}", flush=True)
            elif isinstance(item, ReplyEndEvent):
                if save and item.finished_reason == "error":
                    await save()
                print(f"[回复结束] 结束原因：{item.finished_reason}")
            elif isinstance(item, Msg) and item.usage is not None:
                usage = item.usage
                print(
                    f"本轮 Token：输入 {usage.input_tokens}（缓存命中 {usage.cache_input_tokens}）"
                    f" | 输出 {usage.output_tokens} | 合计 {usage.input_tokens + usage.output_tokens}"
                )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
        handler.close()
        finish_text()


def main() -> None:
    # 修改这些值即可选择本地用户、Agent、会话及存储位置。
    user_id = "local-user"
    agent_id = "assistant"
    session_id = "demo"
    storage_dir = ".sessions/v013"
    # 测试自动压缩时可将预算调小，例如 4096，并单独设置测试会话 ID。
    context_size = 65536
    context_config = ContextConfig(trigger_ratio=0.8, reserve_ratio=0.1)

    dotenv.load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("请在 .env 或环境变量中设置 DEEPSEEK_API_KEY")

    credential = DeepSeekCredential(api_key=SecretStr(api_key))
    base_url = os.getenv("DEEPSEEK_BASE_URL", "").strip()
    if base_url:
        credential.base_url = base_url

    model = DeepSeekChatModel(
        credential=credential,
        context_size=context_size,
        model=os.getenv("DEEPSEEK_MODEL", "").strip() or "deepseek-flash",
    )
    with asyncio.Runner() as runner:
        storage = FileStorage(storage_dir)
        toolkit = Toolkit()
        runner.run(toolkit.add_tool(FunctionTool(add, is_read_only=True)))
        runner.run(toolkit.add_tool(FunctionTool(multiply)))
        if session_id:
            session = runner.run(
                storage.get_session(
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                )
            )
            if session is None:
                session = runner.run(
                    storage.upsert_session(
                        user_id=user_id,
                        agent_id=agent_id,
                        state=AgentState(session_id=session_id),
                    )
                )
                print(f"创建新会话：{session.session_id}")
            else:
                print(
                    f"已恢复会话：{session.session_id}，历史消息 {len(session.state.context)} 条"
                )

        agent = Agent(
            name="助手",
            system_prompt=(
                "请用中文简短回答。计算时使用提供的工具。"
                "如果用户要求先加后乘，请先调用 add，再根据结果调用 multiply。"
            ),
            model=model,
            toolkit=toolkit,
            middlewares=[TimingMiddleware()],
            state=session.state,
            context_config=context_config,
        )

        async def save() -> None:
            await storage.update_session_state(
                user_id=user_id,
                agent_id=agent_id,
                session_id=agent.state.session_id,
                state=agent.state,
            )

        print(
            "已进入流式多轮对话，输入 exit 或 quit 退出。"
            "可测试“先计算 2+3，再把结果乘以 4”。"
        )
        try:
            while True:
                question = read_input(agent)
                if question is None:
                    break
                if not question:
                    continue

                try:
                    previous_summary = agent.state.summary
                    runner.run(print_stream(agent, question, save))
                    if agent.state.summary != previous_summary:
                        print(f"[上下文已压缩] 保留消息 {len(agent.state.context)} 条")
                    runner.run(save())
                    print("[会话已保存]", flush=True)
                except (EOFError, httpx2.TransportError):
                    print("连接中断，请核对工具执行状态后再决定是否重试。")
                except APIError as error:
                    print(
                        f"模型请求失败（{type(error).__name__}），请检查配置或稍后重试。"
                    )
                except OSError:
                    print("会话保存失败，请核对工具执行情况。")
                    break
                except (ValueError, RuntimeError) as error:
                    print(f"回复解析失败：{error}")
        except (EOFError, KeyboardInterrupt):
            print()
        finally:
            try:
                runner.run(model.client.close())
            finally:
                runner.run(storage.aclose())


if __name__ == "__main__":
    main()
