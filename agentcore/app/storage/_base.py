from abc import ABC, abstractmethod

from ...state import AgentState
from ._model import SessionRecord


class StorageBase(ABC):
    """Abstract interface for Agent session state storage."""

    async def __aenter__(self):
        """Start the storage backend when used as an async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        """Release storage resources."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close backend resources. The file backend has none to release."""

    @abstractmethod
    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """Return a session or ``None`` when it does not exist."""
        raise NotImplementedError

    @abstractmethod
    async def upsert_session(
        self,
        user_id: str,
        agent_id: str,
        state: AgentState | None = None,
        session_id: str | None = None,
    ) -> SessionRecord:
        """Create a session or replace the state of an existing session."""
        raise NotImplementedError

    @abstractmethod
    async def update_session_state(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        state: AgentState,
    ) -> None:
        """Update an existing session state."""
        raise NotImplementedError
