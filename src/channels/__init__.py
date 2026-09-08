"""Communication channel adapters."""

from .web import WebChatAdapter
from .email import EmailAdapter

__all__ = ["WebChatAdapter", "EmailAdapter"]
