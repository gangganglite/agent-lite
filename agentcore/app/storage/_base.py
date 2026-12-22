from abc import ABC, abstractmethod

from ._model import SessionRecord
from ...state import AgentState


class StorageBase(ABC):

    @abstractmethod
    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        ...

    @abstractmethod
    async def upsert_session(
        self,
        user_id: str,
        agent_id: str,
        state: AgentState | None = None,
        session_id: str | None = None,
    ) -> SessionRecord:
        ...

    @abstractmethod
    async def update_session_state(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        state: AgentState,
    ) -> None:
        ...