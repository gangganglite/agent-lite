import asyncio
import os

import dotenv
import httpx2
from openai import APIError
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.message import TextBlock, ToolCallBlock
from agentcore.model._deepseek._model import DeepSeekChatModel
from agentcore.tool import FunctionTool, Toolkit
from main import print_usage


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b


async def print_stream(agent: Agent, question: str) -> None:
    """逐段显示回复，完整消息由 Agent 保存到上下文。"""
    printed_tool_calls: set[str] = set()
    print(f"{agent.name}：", end="", flush=True)
    try:
        async for chunk in agent.reply_stream(question):
            for block in chunk.content:
                if isinstance(block, TextBlock):
                    print(block.text, end="", flush=True)
    finally:
        print()

    reply = agent.state.get_reply_message(agent.name)
    if reply is not None:
        for block in reply.content:
            if isinstance(block, ToolCallBlock) and block.id not in printed_tool_calls:
                printed_tool_calls.add(block.id)
                print(
                    f"\n调用工具 {block.name}，正在执行……",
                    flush=True,
                )
    print_usage(reply)


def main() -> None:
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
        model=os.getenv("DEEPSEEK_MODEL", "").strip() or "deepseek-flash",
    )
    with asyncio.Runner() as runner:
        toolkit = Toolkit()
        runner.run(toolkit.add_tool(FunctionTool(add)))
        runner.run(toolkit.add_tool(FunctionTool(multiply)))
        agent = Agent(
            name="助手",
            system_prompt=(
                "请用中文简短回答。计算时使用提供的工具。"
                "如果用户要求先加后乘，请先调用 add，再根据结果调用 multiply。"
            ),
            model=model,
            toolkit=toolkit,
        )

        print(
            "已进入流式多轮对话，输入 exit 或 quit 退出。"
            "可测试“先计算 2+3，再把结果乘以 4”。"
        )
        try:
            while True:
                question = input("我：").strip()
                if question.lower() in {"exit", "quit"}:
                    break
                if not question:
                    continue

                try:
                    runner.run(print_stream(agent, question))
                except (EOFError, httpx2.TransportError):
                    print("连接中断，本轮未保存。请重新提问。")
                except APIError as error:
                    print(f"模型请求失败（{type(error).__name__}），请检查配置或稍后重试。")
                except ValueError as error:
                    print(f"回复解析失败：{error}")
        except (EOFError, KeyboardInterrupt):
            print()
        finally:
            runner.run(model.client.close())


if __name__ == "__main__":
    main()
