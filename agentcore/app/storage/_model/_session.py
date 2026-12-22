from pydantic import BaseModel

from agentcore.state._state import AgentState


class SessionRecord(BaseModel):
    user_id: str
    agent_id: str
    session_id: str
    state: AgentState
    """Mutable runtime state, updated after each chat turn."""