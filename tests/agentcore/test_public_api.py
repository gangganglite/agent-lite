import tomllib
import unittest
from pathlib import Path

from agentcore import __version__
from agentcore.agent import Agent, ContextConfig
from agentcore.app import FileStorage, StorageBase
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
from agentcore.message import Msg, TextBlock, ToolCallBlock, ToolResultBlock
from agentcore.middleware import MiddlewareBase, TimingMiddleware
from agentcore.model import (
    ChatModelBase,
    ChatResponse,
    ChatUsage,
    DeepSeekChatModel,
    FinishedReason,
    StructuredResponse,
)
from agentcore.permission import PermissionContext, PermissionEngine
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


class TestPublicAPI(unittest.TestCase):
    def test_version_matches_pyproject(self) -> None:
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        with pyproject.open("rb") as file:
            self.assertEqual(__version__, tomllib.load(file)["project"]["version"])

    def test_public_symbols_are_importable(self) -> None:
        symbols = [
            Agent,
            ContextConfig,
            FileStorage,
            StorageBase,
            DeepSeekCredential,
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
            Msg,
            TextBlock,
            ToolCallBlock,
            ToolResultBlock,
            MiddlewareBase,
            TimingMiddleware,
            ChatModelBase,
            ChatResponse,
            ChatUsage,
            DeepSeekChatModel,
            FinishedReason,
            StructuredResponse,
            PermissionContext,
            PermissionEngine,
            AgentState,
            ReplyContext,
            FunctionTool,
            ToolBase,
            ToolChunk,
            ToolMiddlewareBase,
            ToolResponse,
            Toolkit,
            ReplyFinishedReason,
        ]
        self.assertTrue(all(symbol is not None for symbol in symbols))
