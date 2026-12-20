import inspect
from typing import Callable, Any

from pydantic import BaseModel, create_model, ConfigDict


def _create_params_model(func: Callable) -> type[BaseModel]:
    '''
    将函数的信息转为一个pydantic对象，以便再后续通过model_json_schema转为输入的参数
    :param func:
    :return:
    '''
    signature = inspect.signature(func)

    fields = {}

    for name, param in signature.parameters.items():

        annotation = param.annotation

        if annotation is inspect.Parameter.empty:
            annotation = Any

        default = param.default

        if default is inspect.Parameter.empty:
            default = ...

        fields[name] = (annotation, default)

    return create_model(
        f"{func.__name__}Params",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )