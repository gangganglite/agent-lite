# fast-agentcore

fast-agentcore 是一个轻量级 Python Agent 框架，已接入 DeepSeek。`0.15` 版本支持多轮对话、工具调用、工具权限确认、会话状态保存、流式事件和 Pydantic 结构化输出。

公共接口位于 `agentcore` 的各个子包中，部分配置和行为仍可能在后续版本调整。

## 安装

需要 Python 3.13 或更高版本。可在项目根目录执行以下命令从源码安装。

```bash
python -m pip install .
```

`0.15` 发布到 Python 包仓库后，也可以指定版本安装。

```bash
python -m pip install fast-agentcore==0.15
```

安装后，在 Python 中使用 `agentcore` 导入框架。设置环境变量 `DEEPSEEK_API_KEY` 后即可调用真实模型。

## 快速开始

```python
import asyncio
import os

from pydantic import SecretStr

from agentcore.agent import Agent
from agentcore.credential import DeepSeekCredential
from agentcore.message import UserMsg
from agentcore.model import DeepSeekChatModel


async def main() -> None:
    credential = DeepSeekCredential(
        api_key=SecretStr(os.environ["DEEPSEEK_API_KEY"]),
    )
    model = DeepSeekChatModel(
        credential=credential,
        model="deepseek-chat",
    )
    agent = Agent(
        name="助手",
        system_prompt="请用中文简短回答。",
        model=model,
    )

    try:
        user_msg = UserMsg(
            name="user",
            content="你好，请介绍一下自己。",
        )
        reply = await agent.reply(user_msg)
        print(reply.get_text_content())
    finally:
        await model.client.close()


asyncio.run(main())
```

## 注册工具

```python
from agentcore.tool import FunctionTool, Toolkit


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


async def build_toolkit() -> Toolkit:
    toolkit = Toolkit()
    await toolkit.add_tool(FunctionTool(add, is_read_only=True))
    return toolkit
```

同步函数和异步函数都可以交给 `FunctionTool`。带有外部副作用的工具默认需要 Agent 权限流程确认，纯只读工具可标记 `is_read_only=True`。

## 结构化输出

```python
from pydantic import BaseModel


class Answer(BaseModel):
    summary: str
    count: int


reply = await agent.reply(
    "总结当前结果并给出数量",
    structured_schema=Answer,
)
print(reply.structured_output)
```

## 会话状态

`AgentState` 保存对话上下文、权限设置和当前回复状态。`FileStorage` 可以把状态保存到本地 JSON 文件，适合开发和单机试用。生产数据库存储需要由业务项目自行实现 `StorageBase` 适配器。

## 测试

在源码仓库中运行离线测试：

```bash
uv run python -m unittest discover -s tests -t .
```

详细的公开导入方式、接口范围和与 AgentScope 的差异见 [公共 API 与发布说明](docs/公共API与发布说明.md)。
