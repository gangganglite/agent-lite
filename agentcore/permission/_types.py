"""Tool permission types.

The public names follow AgentScope.  V0.13.1 keeps the policy model small and
uses exact tool-name rules.  Input-sensitive rules can be added later without
changing the decision interface.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class PermissionMode(StrEnum):
    """How the permission engine handles operations that need confirmation."""

    DEFAULT = "default"
    ACCEPT_EDITS = "accept_edits"
    EXPLORE = "explore"
    BYPASS = "bypass"
    DONT_ASK = "dont_ask"


class PermissionBehavior(StrEnum):
    """The result of a permission check."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"
    PASSTHROUGH = "passthrough"


@dataclass
class PermissionDecision:
    """Decision returned by a tool or by :class:`PermissionEngine`."""

    behavior: PermissionBehavior
    message: str
    decision_reason: str | None = None
    updated_input: dict[str, Any] | None = None
    suggested_rules: list["PermissionRule"] | None = None
    bypass_immune: bool = False


class PermissionRule(BaseModel):
    """A rule for one tool name.

    ``rule_content`` is reserved for input-sensitive matching in a later
    version.  V0.13.1 treats a non-empty rule as a tool-level rule.
    """

    tool_name: str = Field(min_length=1)
    rule_content: str | None = None
    behavior: PermissionBehavior
    source: str = "session"


class AdditionalWorkingDirectory(BaseModel):
    """A directory declaration reserved for future file tools."""

    path: str
    source: str = "session"


class PermissionContext(BaseModel):
    """Persistent permission settings for one Agent session."""

    mode: PermissionMode = PermissionMode.DEFAULT
    working_directories: dict[str, AdditionalWorkingDirectory] = Field(
        default_factory=dict,
    )
    allow_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    deny_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    ask_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
