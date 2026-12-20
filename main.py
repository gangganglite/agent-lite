import asyncio
import os

import dotenv
from openai import APIError
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.message import Msg
from agentcore.model._deepseek._model import DeepSeekChatModel


def print_usage(reply: Msg | None) -> None:
    """模型提供用量时，在回复下方显示结束原因和本轮 Token 统计。"""
    if reply is None or reply.usage is None:
        return

    usage = reply.usage
    print(
        f"本轮 Token："
        f" | 输入 {usage.input_tokens}（缓存命中 {usage.cache_input_tokens}）"
        f" | 输出 {usage.output_tokens} | 合计 {usage.input_tokens + usage.output_tokens}"
        f"结束原因: {reply.finished_reason or '未知'}"
    )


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
    agent = Agent(name="助手", system_prompt="请用中文简短回答。", model=model)

    print("已进入多轮对话，输入 exit 或 quit 退出。")
    # 多轮请求共用一个事件循环，等待键盘输入时可直接按 Ctrl+C 退出。
    with asyncio.Runner() as runner:
        try:
            while True:
                question = input("我：").strip()
                if question.lower() in {"exit", "quit"}:
                    break
                if not question:
                    continue

                try:
                    reply = runner.run(agent.reply(question))
                except APIError as error:
                    print(f"模型请求失败（{type(error).__name__}），请检查配置或稍后重试。")
                except ValueError as error:
                    print(f"回复解析失败：{error}")
                else:
                    print(f"{agent.name}：{reply.get_text_content()}")
                    print_usage(reply)
        except (EOFError, KeyboardInterrupt):
            print()
        finally:
            runner.run(model.client.close())


if __name__ == "__main__":
    main()
