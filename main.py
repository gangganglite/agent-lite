import argparse
import asyncio
import os
import dotenv
import httpx2
from pydantic import SecretStr

from agentcore.agent._agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.model._deepseek._model import DeepSeekChatModel

dotenv.load_dotenv()

async def main(question: str | None) -> None:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    base_url = os.getenv("DEEPSEEK_BASE_URL", "").strip()

    credential = DeepSeekCredential(api_key=SecretStr(api_key),base_url=base_url)
    model = DeepSeekChatModel(
        credential=credential,
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
    )
    agent = Agent(name="助手", system_prompt="请用中文简短回答。", model=model)
    reply = await agent.reply(question or "你好，请简单介绍一下自己。")
    print(f"{agent.name}：{reply}")
    print(f"{agent.name}：{reply.content}")


if __name__ == "__main__":
    question = "你好！1+1="
    asyncio.run(main(question))
