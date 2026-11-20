"""
CHANAKYA Agent Memory

Manages conversation history and context for the LLM.
Separate from the incident state — this is for LLM context management.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Message:
    """A single conversation message."""
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


class ConversationMemory:
    """
    Manages the conversation transcript for the LLM.
    Handles context window management by truncating old messages.
    """

    def __init__(self, max_messages: int = 50, system_prompt: str = ""):
        self.max_messages = max_messages
        self.system_prompt = system_prompt
        self.messages: List[Message] = []

        if system_prompt:
            self.messages.append(Message(role="system", content=system_prompt))

    def add_user_message(self, content: str):
        """Add a user message."""
        self.messages.append(Message(role="user", content=content))
        self._truncate()

    def add_assistant_message(self, content: str):
        """Add an assistant response."""
        self.messages.append(Message(role="assistant", content=content))
        self._truncate()

    def add_system_context(self, content: str):
        """Add a system context message (for grounding data)."""
        self.messages.append(Message(role="system", content=content))
        self._truncate()

    def get_messages(self) -> List[Dict[str, str]]:
        """Get messages formatted for the LLM API."""
        return [m.to_dict() for m in self.messages]

    def get_recent_messages(self, n: int = 10) -> List[Dict[str, str]]:
        """Get the N most recent messages."""
        # Always include system prompt
        system_msgs = [m for m in self.messages if m.role == "system"]
        other_msgs = [m for m in self.messages if m.role != "system"]
        recent = other_msgs[-n:] if len(other_msgs) > n else other_msgs

        result = [m.to_dict() for m in system_msgs[:1]]  # First system prompt
        result.extend(m.to_dict() for m in recent)
        return result

    def clear(self):
        """Clear all messages except the system prompt."""
        system = [m for m in self.messages if m.role == "system"]
        self.messages = system[:1] if system else []

    def _truncate(self):
        """Truncate messages to fit within max_messages, preserving system prompt."""
        if len(self.messages) <= self.max_messages:
            return

        # Keep system prompt
        system = [m for m in self.messages if m.role == "system"]
        others = [m for m in self.messages if m.role != "system"]

        # Keep recent messages
        keep = self.max_messages - len(system[:1])
        self.messages = system[:1] + others[-keep:]

    def get_history_display(self) -> List[str]:
        """Get formatted history for display."""
        lines = []
        for m in self.messages:
            if m.role == "system":
                continue
            role = "USER" if m.role == "user" else "CHANAKYA"
            lines.append(f"[{m.timestamp[:19]}] {role}: {m.content[:100]}...")
        return lines

    @property
    def message_count(self) -> int:
        return len([m for m in self.messages if m.role != "system"])
