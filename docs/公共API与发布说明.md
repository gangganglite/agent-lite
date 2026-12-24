# 公共 API 与发布说明

本文档适用于 `fast-agentcore 0.15`。建议使用下列公共导入路径。以 `_` 开头的内部模块不属于公共 API。

## 推荐导入路径

```python
from agentcore.agent import Agent, ContextConfig
from agentcore.app import FileStorage, SessionRecord, StorageBase
from agentcore.credential import DeepSeekCredential
from agentcore.event import (
    ConfirmResult,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ModelDeltaEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireUserConfirmEvent,
    ToolResultDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentcore.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentcore.middleware import MiddlewareBase, TimingMiddleware
from agentcore.model import (
    ChatModelBase,
    ChatResponse,
    ChatUsage,
    DeepSeekChatModel,
    FinishedReason,
    StructuredResponse,
)
from agentcore.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentcore.state import AgentState, ReplyContext
from agentcore.tool import (
    FunctionTool,
    ToolBase,
    ToolChunk,
    ToolMiddlewareBase,
    ToolResponse,
    Toolkit,
)
from agentcore.types import ReplyFinishedReason
```

## 主要调用方式

```python
reply = await agent.reply("问题")
reply = await agent.reply(UserMsg(name="user", content="问题"))
reply = await agent.reply([
    UserMsg(name="user", content="第一条消息"),
    UserMsg(name="user", content="第二条消息"),
])
reply = await agent.reply("问题", structured_schema=OutputModel)

async for event in agent.reply_stream(
    "问题",
    structured_schema=OutputModel,
    yield_final_msg=True,
):
    ...
```

`reply()` 返回完整 `Msg`。`reply_stream()` 默认只返回事件，设置 `yield_final_msg=True` 后也会返回最终 `Msg`。结构化结果保存在 `Msg.structured_output`。

Toolkit 当前接口：

```python
await toolkit.add_tool(FunctionTool(func), group="basic")
tool = await toolkit.get_tool("tool_name")
schemas = await toolkit.get_tool_schemas(groups=["basic"])
result = await toolkit.call_tool("tool_name", {"arg": "value"})

async for item in toolkit.call_tool_stream(tool_call, state=agent.state):
    ...
```

`call_tool()` 保留便捷的非流式返回方式。Agent 内部使用 `call_tool_stream()` 消费 `ToolChunk` 和最终 `ToolResponse`。

## 兼容范围和已知差异

- 目前只内置 DeepSeek 模型适配器，模型抽象和响应结构可由其他适配器继承使用。
- `Agent.reply()` 支持字符串、单个 `Msg` 和 `list[Msg]`。恢复流程接收确认或中断事件，暂不支持 AgentScope 的 `None` 输入语义。
- Toolkit 的流式调用名称是 `call_tool_stream()`，AgentScope 使用 `call_tool(tool_call, state)`。
- 事件目前作为进程内 Python 对象使用，尚未承诺稳定的 JSON 事件协议或跨服务序列化格式。
- 权限确认按单 Agent、单会话、串行方式执行，每次确认一个工具调用。
- `FileStorage` 是本地开发存储。业务数据库需要通过 `StorageBase` 实现适配。
- 结构化输出使用内部工具调用和 Pydantic 校验，目前只接受 `BaseModel` 子类。
- `ChatModelBase.generate_structured_output()` 是模型层独立接口，Agent 的 `structured_schema` 流程当前使用内置结构化输出工具。
- 工具多模态结果、MCP、Agent 间通信和多模型适配不属于当前版本的支持范围。

## 版本策略

`0.15` 的部分配置和行为仍可能在后续版本调整。发布前应在独立环境中验证构建和安装，检查依赖、文档和兼容性约定。

本地验证发布产物：

```bash
uv build
python -m pip install --target /tmp/fast-agentcore-install dist/fast_agentcore-0.15-py3-none-any.whl
PYTHONPATH=/tmp/fast-agentcore-install python -P -c "from agentcore.agent import Agent; from agentcore.model import DeepSeekChatModel"
```
