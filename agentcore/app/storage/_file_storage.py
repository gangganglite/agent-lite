import os
import tempfile
from pathlib import Path

from agentcore.app.storage._base import StorageBase
from agentcore.app.storage._model import SessionRecord
from agentcore.state import AgentState


class FileStorage(StorageBase):
    """Persist sessions as JSON files on the local filesystem.

    Files are partitioned by ``user_id`` and ``agent_id`` so equal session IDs
    belonging to different users or Agents never share a file.
    """

    def __init__(self, base_dir: str | Path = ".sessions") -> None:
        self.base_dir = Path(base_dir)

    @staticmethod
    def _validate_identifier(value: str, field_name: str) -> str:
        """Validate one path component used by the session storage."""
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field_name} must be a non-empty string")
        if value in {".", ".."} or "\x00" in value:
            raise ValueError(f"invalid {field_name}")
        if "/" in value or "\\" in value:
            raise ValueError(f"{field_name} must be a single path component")
        return value

    def _get_session_path(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> Path:
        """Return the validated path of a session JSON file."""
        user_id = self._validate_identifier(user_id, "user_id")
        agent_id = self._validate_identifier(agent_id, "agent_id")
        session_id = self._validate_identifier(session_id, "session_id")
        return self.base_dir / user_id / agent_id / f"{session_id}.json"

    @staticmethod
    def _write_text_atomically(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = temporary.name
                temporary.write(text)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass

    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """Load and validate a session from JSON."""
        path = self._get_session_path(user_id, agent_id, session_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        record = SessionRecord.model_validate_json(text)
        if (
            record.user_id != user_id
            or record.agent_id != agent_id
            or record.session_id != session_id
        ):
            raise ValueError("session record key does not match its storage path")
        return record

    async def upsert_session(
        self,
        user_id: str,
        agent_id: str,
        state: AgentState | None = None,
        session_id: str | None = None,
    ) -> SessionRecord:
        """Create or replace a session record.

        If ``state`` is omitted and the session already exists, its current
        state is returned. Otherwise a new state is created.
        """
        user_id = self._validate_identifier(user_id, "user_id")
        agent_id = self._validate_identifier(agent_id, "agent_id")

        if session_id is not None:
            session_id = self._validate_identifier(session_id, "session_id")

        if state is None and session_id is not None:
            existing = await self.get_session(user_id, agent_id, session_id)
            if existing is not None:
                return existing

        if state is None:
            state = AgentState(session_id=session_id) if session_id else AgentState()
        elif session_id is not None and state.session_id != session_id:
            raise ValueError("session_id must match state.session_id")

        session_id = state.session_id
        record = SessionRecord(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            state=state,
        )
        path = self._get_session_path(user_id, agent_id, session_id)
        self._write_text_atomically(path, record.model_dump_json(indent=2))
        return record

    async def update_session_state(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        state: AgentState,
    ) -> None:
        """Update an existing session without changing its ownership."""
        path = self._get_session_path(user_id, agent_id, session_id)
        if state.session_id != session_id:
            raise ValueError("session_id must match state.session_id")
        if not path.is_file():
            raise KeyError(
                f"session not found: {user_id}/{agent_id}/{session_id}",
            )

        record = SessionRecord(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            state=state,
        )
        self._write_text_atomically(path, record.model_dump_json(indent=2))
