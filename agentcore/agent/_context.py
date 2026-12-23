"""上下文切分只替换边界消息，不改动原消息和 Block。"""

from agentcore.message import Msg, ToolCallBlock, ToolResultBlock


def safe_boundaries(messages: list[Msg]) -> list[tuple[int, int]]:
    """返回所有可切分的 (消息索引, Block 索引)，包括起点。

    同一批工具可以交错返回。直到前面的调用都已完成，才允许切分。
    未完成调用及之后的内容始终位于最后一个可切分位置之后。
    """
    boundaries = [(0, 0)]
    pending: set[str] = set()
    for i, msg in enumerate(messages):
        for j, block in enumerate(msg.content, start=1):
            if isinstance(block, ToolCallBlock):
                if block.id in pending:
                    raise ValueError(f"重复的工具调用 ID：{block.id}")
                pending.add(block.id)
            elif isinstance(block, ToolResultBlock):
                if block.id not in pending:
                    raise ValueError(f"未配对的工具结果：{block.id}")
                pending.remove(block.id)
            if not pending:
                boundaries.append((i + 1, 0) if j == len(msg.content) else (i, j))
    return boundaries


def split_at(
    messages: list[Msg],
    boundary: tuple[int, int],
) -> tuple[list[Msg], list[Msg]]:
    i, j = boundary
    older, recent = messages[:i], messages[i:]
    if j:
        msg = messages[i]
        older.append(msg.model_copy(update={"content": msg.content[:j]}))
        recent[0] = msg.model_copy(update={"content": msg.content[j:]})
    return older, recent
