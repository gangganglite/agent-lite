# agent-lite

运行 `uv run python -m unittest -v` 执行离线自动化测试，检查模型收到的消息顺序和 Agent 返回的文本。

设置环境变量 `DEEPSEEK_API_KEY` 后，运行 `uv run main.py` 即可请求 DeepSeek 介绍自己。也可以用 `uv run main.py "什么是 Agent？"` 提问。每次调用都可能产生费用。默认模型为 `deepseek-chat`，可用 `DEEPSEEK_MODEL` 指定其他模型。

阅读代码时可以从 `Agent.reply()` 开始。它组装系统提示词和当前问题，调用 `ChatModelBase.__call__()`。基类把请求交给 `DeepSeekChatModel._call_api()`，由它调用 SDK 并返回文本。每次调用相互独立。
