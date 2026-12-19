import asyncio
import os

import dotenv
from openai import APIError
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.model._deepseek._model import DeepSeekChatModel


def main() -> None:
    dotenv.load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    base_url = os.getenv("DEEPSEEK_BASE_URL", "").strip()

    credential = DeepSeekCredential(api_key=SecretStr(api_key))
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
                    print(f"{agent.name}：{reply.content}")
        except (EOFError, KeyboardInterrupt):
            print()
        finally:
            runner.run(model.client.close())


if __name__ == "__main__":
    main()
