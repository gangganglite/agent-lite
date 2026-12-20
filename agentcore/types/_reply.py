from enum import StrEnum


class ReplyFinishedReason(StrEnum):
    """
    For Agent
    The reason a reply finished.
    """

    COMPLETED = "completed"
    LENGTH = "length"
    INTERRUPTED = "interrupted"
    EXCEED_MAX_ITERS = "exceed_max_iters"
    ERROR = "error"