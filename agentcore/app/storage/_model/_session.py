from pydantic import BaseModel, model_validator

from agentcore.state._state import AgentState


class SessionRecord(BaseModel):
    """A persisted Agent state belonging to one user and Agent."""

    user_id: str
    agent_id: str
    session_id: str
    state: AgentState
    """Mutable runtime state, updated after each chat turn."""

    @model_validator(mode="after")
    def validate_session_id(self) -> "SessionRecord":
        """Keep the record key and the embedded state in sync."""
        if self.state.session_id != self.session_id:
            raise ValueError(
                "session_id must match state.session_id",
            )
        return self
