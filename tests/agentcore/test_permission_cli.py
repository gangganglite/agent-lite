import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2

import main_async
from agentcore.app.storage import FileStorage
from agentcore.model._deepseek._model import DeepSeekChatModel
from tests.agentcore.test_function_calling import DeepSeekStream, text_event, tool_delta


class TestPermissionCLI(unittest.TestCase):
    def test_restart_waiting_reply(self):
        requests = []
        responses = iter(
            [
                tool_delta("a", "add", '{"a":2,"b":3}'),
                tool_delta("b", "multiply", '{"a":5,"b":4}'),
                text_event("20"),
            ]
        )

        def handler(request):
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DeepSeekStream([next(responses)]),
            )

        def model(**kwargs):
            client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
            return DeepSeekChatModel(http_client=client, **kwargs)

        executed = []

        def multiply(a: int, b: int) -> int:
            executed.append((a, b))
            return a * b

        with TemporaryDirectory() as folder:
            for commands in (["先加再乘", "exit"], ["y", "exit"]):
                stdout = StringIO()
                with (
                    patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline"}, clear=True),
                    patch.object(main_async.dotenv, "load_dotenv"),
                    patch.object(main_async, "DeepSeekChatModel", model),
                    patch.object(main_async, "multiply", multiply),
                    patch.object(
                        main_async, "FileStorage", return_value=FileStorage(folder)
                    ),
                    patch("builtins.input", side_effect=commands),
                    redirect_stdout(stdout),
                ):
                    main_async.main()
                if commands[0] != "y":
                    self.assertNotIn("[回复结束]", stdout.getvalue())
                    self.assertIn("待确认工具", stdout.getvalue())
                    self.assertEqual(len(requests), 2)
                    self.assertEqual(executed, [])
                else:
                    self.assertNotIn("[回复开始]", stdout.getvalue())
                    self.assertIn("[模型开始 #3]", stdout.getvalue())
                    self.assertIn("助手：20", stdout.getvalue())
        self.assertEqual(executed, [(5, 4)])
        self.assertEqual(len(requests), 3)
        self.assertEqual(
            [m["content"] for m in requests[-1]["messages"] if m["role"] == "tool"],
            ["5", "20"],
        )
