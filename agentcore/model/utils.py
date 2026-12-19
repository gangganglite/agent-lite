from agentcore.model._model_response import FinishedReason


def _chat_finish_reason(choices: list) -> FinishedReason:
    """Normalize the finish reason of the selected chat choice."""
    reason = getattr(choices[0], "finish_reason", None) if choices else None
    if reason in ("content_filter", "sensitive"):
        return FinishedReason.CONTENT_FILTER
    if reason == "length":
        return FinishedReason.LENGTH
    return FinishedReason.COMPLETED
