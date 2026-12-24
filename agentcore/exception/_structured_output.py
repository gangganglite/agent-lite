class StructuredOutputError(ValueError):
    """模型没有生成符合要求的结构化输出。"""


class StructuredOutputValidationError(StructuredOutputError):
    """结构化结果没有通过 Schema 校验。"""
