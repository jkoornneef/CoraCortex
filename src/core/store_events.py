"""
Lightweight change-detection for stores.

Every store that inherits from :class:`ChangeTracked` gets a monotonically
increasing ``version`` counter.  Every write (create / update / delete /
complete) bumps the version.  The Gradio UI polls ``store.version`` and
refreshes when the value changes — no explicit callback wiring needed.

Usage::

    class MyStore(ChangeTracked):
        def create(self, ...):
            item = ...  # real work
            self._bump()          # ← single call after mutation
            return item

    # In Gradio:
    if store.version != last_seen_version:
        refresh_ui()
        last_seen_version = store.version
"""

from __future__ import annotations

import threading


class ChangeTracked:
    """Mixin that adds a ``version`` counter to a store.

    Subclass stores should call :meth:`_bump` after every write operation
    (create, update, delete, complete, etc.).
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # Initialize version on the class so instances share a default.
        if not hasattr(cls, "version"):
            cls.version = 0

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        if not hasattr(self, "_lock"):
            self._lock = threading.Lock()
        if not hasattr(self, "_version"):
            self._version = 0

    @property
    def version(self) -> int:  # type: ignore[override]
        """Monotonically increasing counter — bumped on every write."""
        if not hasattr(self, "_version"):
            self._version = 0
        return self._version

    def _bump(self) -> int:
        """Increment the version counter.  Thread-safe.  Returns new value."""
        if not hasattr(self, "_lock"):
            self._lock = threading.Lock()
        if not hasattr(self, "_version"):
            self._version = 0
        with self._lock:
            self._version += 1
            return self._version
