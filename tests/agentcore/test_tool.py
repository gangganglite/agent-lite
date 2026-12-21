import unittest

from pydantic import ValidationError

from agentcore.tool import FunctionTool, Toolkit


def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


async def multiply(a: int, b: int = 2) -> int:
    """计算两个整数的乘积。"""
    return a * b


class TestFunctionTool(unittest.IsolatedAsyncioTestCase):
    def test_metadata_from_function(self) -> None:
        tool = FunctionTool(add)
        self.assertEqual(tool.name, "add")
        self.assertEqual(tool.description, "计算两个整数的和。")

    def test_explicit_metadata_overrides_function(self) -> None:
        tool = FunctionTool(add, name="sum_ints", description="整数相加")
        self.assertEqual(tool.name, "sum_ints")
        self.assertEqual(tool.description, "整数相加")

    def test_schema_matches_function_signature(self) -> None:
        """必填参数和默认值应与实际调用一致。"""
        schema = FunctionTool(multiply).input_schema
        self.assertEqual(schema["type"], "object")
        self.assertEqual(schema["required"], ["a"])
        self.assertIs(schema["additionalProperties"], False)
        fields = schema["properties"]
        self.assertEqual(set(fields), {"a", "b"})
        self.assertEqual(fields["a"]["type"], "integer")
        self.assertEqual(fields["b"]["type"], "integer")
        self.assertEqual(fields["b"]["default"], 2)

    async def test_sync_function(self) -> None:
        self.assertEqual(await FunctionTool(add).call(a=2, b=3), 5)

    async def test_async_function_with_default_and_override(self) -> None:
        tool = FunctionTool(multiply)
        self.assertEqual(await tool.call(a=3), 6)
        self.assertEqual(await tool.call(a=3, b=4), 12)

    async def test_unannotated_parameter(self) -> None:
        def echo(value):
            return value

        tool = FunctionTool(echo)
        self.assertEqual(tool.description, "")
        self.assertEqual(tool.input_schema["required"], ["value"])
        self.assertEqual(await tool.call(value={"a": 1}), {"a": 1})

    async def test_invalid_arguments_do_not_execute_function(self) -> None:
        """缺失、类型错误和多余参数均应在执行前被拒绝。"""
        calls = []

        def record(value: int) -> None:
            calls.append(value)

        tool = FunctionTool(record)
        for arguments, field in (
            ({}, "value"),
            ({"value": "不是整数"}, "value"),
            ({"value": 1, "extra": 2}, "extra"),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValidationError) as error:
                    await tool.call(**arguments)
                self.assertEqual(error.exception.errors()[0]["loc"], (field,))
        self.assertEqual(calls, [])


class TestToolkit(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.toolkit = Toolkit()
        self.add_tool = FunctionTool(add)
        await self.toolkit.add_tool(self.add_tool)

    async def test_registration_is_local_to_toolkit(self) -> None:
        self.assertIs(await self.toolkit.get_tool("add"), self.add_tool)
        other = Toolkit()
        self.assertIsNone(await other.get_tool("add"))
        self.assertEqual(await other.get_tool_schemas(), [])

    async def test_duplicate_name_keeps_original_tool(self) -> None:
        with self.assertRaisesRegex(ValueError, "add"):
            await self.toolkit.add_tool(FunctionTool(multiply, name="add"))
        self.assertEqual(await self.toolkit.call_tool("add", {"a": 2, "b": 3}), 5)

    async def test_unknown_tool(self) -> None:
        self.assertIsNone(await self.toolkit.get_tool("missing"))
        with self.assertRaisesRegex(ValueError, "missing"):
            await self.toolkit.call_tool("missing", {})

    async def test_export_tool_schemas(self) -> None:
        product = FunctionTool(multiply, name="product")
        await self.toolkit.add_tool(product)
        schemas = await self.toolkit.get_tool_schemas()
        self.assertCountEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "计算两个整数的和。",
                        "parameters": self.add_tool.input_schema,
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "product",
                        "description": "计算两个整数的乘积。",
                        "parameters": product.input_schema,
                    },
                },
            ],
        )

    async def test_call_tools_by_registered_name(self) -> None:
        await self.toolkit.add_tool(FunctionTool(multiply, name="product"))
        arguments = {"a": 2, "b": 3}
        self.assertEqual(await self.toolkit.call_tool("add", arguments), 5)
        self.assertEqual(await self.toolkit.call_tool("product", arguments), 6)

    async def test_missing_argument_reports_field(self) -> None:
        with self.assertRaises(ValidationError) as error:
            await self.toolkit.call_tool("add", {"a": 2})
        self.assertEqual(error.exception.errors()[0]["loc"], ("b",))
