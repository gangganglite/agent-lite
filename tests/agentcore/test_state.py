import unittest

from agentcore.message import (
    AssistantMsg,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
)
from agentcore.permission import PermissionContext, PermissionMode
from agentcore.state import AgentState


class TestAgentStateToolProgress(unittest.TestCase):
    def make_state(self) -> AgentState:
        state = AgentState()
        state.reply_context.reply_id = "reply-1"
        state.context.append(
            AssistantMsg(
                name="助手",
                id="reply-1",
                content=[
                    ToolCallBlock(
                        id="read-1",
                        name="read_data",
                        input="{}",
                        state=ToolCallState.FINISHED,
                    ),
                    ToolResultBlock(
                        id="read-1",
                        name="read_data",
                        output="ok",
                        state=ToolResultState.SUCCESS,
                    ),
                    ToolCallBlock(
                        id="export-1",
                        name="export_data",
                        input="{}",
                        state=ToolCallState.ASKING,
                    ),
                    ToolCallBlock(
                        id="external-1",
                        name="external_job",
                        input="{}",
                        state=ToolCallState.SUBMITTED,
                    ),
                ],
            )
        )
        return state

    def test_tool_block_defaults_are_backward_compatible(self) -> None:
        call = ToolCallBlock(id="call-1", name="add", input="{}")
        result = ToolResultBlock(id="call-1", name="add", output="3")

        self.assertEqual(call.state, ToolCallState.PENDING)
        self.assertEqual(result.state, ToolResultState.SUCCESS)

        restored_call = ToolCallBlock.model_validate_json(call.model_dump_json())
        restored_result = ToolResultBlock.model_validate_json(result.model_dump_json())
        self.assertEqual(restored_call.state, ToolCallState.PENDING)
        self.assertEqual(restored_result.state, ToolResultState.SUCCESS)

    def test_old_session_context_without_state_fields_can_be_loaded(self) -> None:
        state = AgentState.model_validate(
            {
                "session_id": "session-1",
                "context": [
                    {
                        "id": "reply-1",
                        "name": "助手",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_call",
                                "id": "call-1",
                                "name": "add",
                                "input": '{"a": 1, "b": 2}',
                            },
                            {
                                "type": "tool_result",
                                "id": "call-1",
                                "name": "add",
                                "output": "3",
                            },
                        ],
                    }
                ],
            }
        )
        self.assertEqual(state.context[0].content[0].state, ToolCallState.PENDING)
        self.assertEqual(state.context[0].content[1].state, ToolResultState.SUCCESS)
        self.assertEqual(state.get_unfinished_tool_calls(), [])

    def test_unfinished_and_awaiting_calls(self) -> None:
        state = self.make_state()

        unfinished = state.get_unfinished_tool_calls("助手")
        self.assertEqual([call.id for call in unfinished], ["export-1", "external-1"])
        self.assertEqual(
            [call.id for call in state.get_awaiting_tool_calls("助手")],
            ["export-1", "external-1"],
        )
        self.assertTrue(state.has_awaiting_tool_calls())

    def test_result_closes_submitted_call(self) -> None:
        state = self.make_state()
        state.context[-1].content.append(
            ToolResultBlock(
                id="external-1",
                name="external_job",
                output="done",
                state=ToolResultState.SUCCESS,
            )
        )

        self.assertEqual(
            [call.id for call in state.get_unfinished_tool_calls()], ["export-1"]
        )
        self.assertEqual(
            [call.id for call in state.get_awaiting_tool_calls()], ["export-1"]
        )

    def test_seen_tool_ids_are_persisted_in_reply_context(self) -> None:
        state = AgentState()
        state.remember_tool_call("call-1")
        state.remember_tool_call("call-1")

        self.assertTrue(state.has_seen_tool_call("call-1"))
        self.assertFalse(state.has_seen_tool_call("call-2"))
        restored = AgentState.model_validate_json(state.model_dump_json())
        self.assertTrue(restored.has_seen_tool_call("call-1"))

    def test_permission_context_is_part_of_session_state(self) -> None:
        state = AgentState(
            permission_context=PermissionContext(mode=PermissionMode.DONT_ASK)
        )
        restored = AgentState.model_validate_json(state.model_dump_json())
        self.assertEqual(restored.permission_context.mode, PermissionMode.DONT_ASK)

    def test_structured_output_state_is_persisted(self) -> None:
        state = AgentState()
        state.reply_context.structured_schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        state.reply_context.structured_output = {"answer": "ok"}
        state.reply_context.structured_attempts = 2

        restored = AgentState.model_validate_json(state.model_dump_json())
        self.assertEqual(
            restored.reply_context.structured_output,
            {"answer": "ok"},
        )
        self.assertEqual(restored.reply_context.structured_attempts, 2)

    def test_name_filter_does_not_expose_other_agents_calls(self) -> None:
        state = self.make_state()
        state.context.append(
            AssistantMsg(
                name="其他 Agent",
                content=[
                    ToolCallBlock(
                        id="other-1",
                        name="export_data",
                        input="{}",
                        state=ToolCallState.ASKING,
                    )
                ],
            )
        )
        self.assertEqual(
            [call.id for call in state.get_awaiting_tool_calls("助手")],
            ["export-1", "external-1"],
        )
