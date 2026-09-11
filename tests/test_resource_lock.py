"""
Tests for the generic resource lock.

Covers:
- Basic acquire/release
- Mutual exclusion (only one holder at a time)
- User priority claiming and idle timeout
- Context manager guard()
- Disabled lock (passthrough)
- Config parsing from YAML
"""

from __future__ import annotations

import threading
import time

import pytest

from src.llm.resource_lock import ResourceLock, ResourceLockConfig, _ResourceGuard
from src.config import AppConfig, ResourceLockConfig as ConfigRLC


# ---------------------------------------------------------------------------
# Tests: ResourceLockConfig
# ---------------------------------------------------------------------------

class TestResourceLockConfig:
    def test_defaults(self):
        cfg = ResourceLockConfig()
        assert cfg.enabled is True
        assert cfg.idle_timeout == 120.0
        assert cfg.resource_name == "llm"

    def test_custom(self):
        cfg = ResourceLockConfig(enabled=False, idle_timeout=60, resource_name="ocr")
        assert cfg.enabled is False
        assert cfg.idle_timeout == 60
        assert cfg.resource_name == "ocr"


# ---------------------------------------------------------------------------
# Tests: Basic acquire/release
# ---------------------------------------------------------------------------

class TestResourceLockBasic:
    def test_acquire_release(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        assert lock.acquire("task1")
        assert not lock.is_free
        assert lock._held_by == "task1"
        lock.release("task1")
        assert lock.is_free

    def test_disabled_lock_always_succeeds(self):
        lock = ResourceLock(ResourceLockConfig(enabled=False))
        assert lock.acquire("task1")
        assert lock.is_free  # never actually locked
        lock.release("task1")

    def test_mutual_exclusion(self):
        """Two threads cannot hold the lock simultaneously."""
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        results = []

        def holder(task_id, duration):
            lock.acquire(task_id)
            results.append(f"{task_id}_in")
            time.sleep(duration)
            results.append(f"{task_id}_out")
            lock.release(task_id)

        t1 = threading.Thread(target=holder, args=("A", 0.3))
        t2 = threading.Thread(target=holder, args=("B", 0.1))
        t1.start()
        time.sleep(0.05)  # let A acquire first
        t2.start()
        t1.join(timeout=2)
        t2.join(timeout=2)

        # A should have released before B acquired
        assert results.index("A_out") < results.index("B_in")

    def test_stats_tracking(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        lock.acquire("t1")
        lock.release("t1")
        lock.acquire("t2")
        lock.release("t2")
        assert lock.stats["total_acquisitions"] == 2


# ---------------------------------------------------------------------------
# Tests: User priority
# ---------------------------------------------------------------------------

class TestResourceLockPriority:
    def test_user_priority_blocks_background(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=0.3))
        lock.acquire("bg_task")

        # Claim user priority — background should be blocked after release
        lock.claim_user_priority("chat")
        assert lock.is_user_active

        # Release the background task
        lock.release("bg_task")

        # New acquire should block while user is active
        acquired = [False]
        def try_acquire():
            acquired[0] = lock.acquire("bg2", timeout=5.0)

        t = threading.Thread(target=try_acquire)
        t.start()
        time.sleep(0.15)
        assert not acquired[0]  # still blocked

        # Wait for idle timeout (0.3s + margin for thread scheduling)
        t.join(timeout=5)
        time.sleep(0.1)  # let the acquire loop pick up the cleared flag
        assert acquired[0]  # should have acquired after timeout
        assert not lock.is_user_active

    def test_release_user_priority(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        lock.claim_user_priority()
        assert lock.is_user_active
        lock.release_user_priority()
        assert not lock.is_user_active

    def test_multiple_claims_reset_timer(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=0.3))
        lock.claim_user_priority()
        time.sleep(0.2)
        lock.claim_user_priority()  # reset timer
        time.sleep(0.25)
        assert lock.is_user_active  # should still be active
        time.sleep(0.2)
        assert not lock.is_user_active  # now expired


# ---------------------------------------------------------------------------
# Tests: Context manager guard()
# ---------------------------------------------------------------------------

class TestResourceGuard:
    def test_guard_acquire_release(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        with lock.guard("task1"):
            assert not lock.is_free
        assert lock.is_free

    def test_guard_releases_on_exception(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        with pytest.raises(ValueError):
            with lock.guard("task1"):
                raise ValueError("test")
        assert lock.is_free


# ---------------------------------------------------------------------------
# Tests: Shutdown
# ---------------------------------------------------------------------------

class TestResourceLockShutdown:
    def test_shutdown_releases_everything(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True))
        lock.acquire("task1")
        lock.claim_user_priority()
        lock.shutdown()
        assert lock.is_free
        assert not lock.is_user_active


# ---------------------------------------------------------------------------
# Tests: AppConfig resource_lock parsing
# ---------------------------------------------------------------------------

class TestAppConfigResourceLock:
    def test_default_config_has_resource_lock(self):
        config = AppConfig()
        assert config.resource_lock is not None
        assert config.resource_lock.enabled is True
        assert config.resource_lock.idle_timeout == 120.0

    def test_yaml_resource_lock(self, tmp_path):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "resource_lock:\n"
            "  enabled: false\n"
            "  idle_timeout: 60\n"
            "  resource_name: ocr\n",
            encoding="utf-8",
        )
        config = AppConfig.from_file(str(config_file))
        assert config.resource_lock.enabled is False
        assert config.resource_lock.idle_timeout == 60.0
        assert config.resource_lock.resource_name == "ocr"

    def test_env_override(self, tmp_path, monkeypatch):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "resource_lock:\n"
            "  enabled: true\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("CORA_RESOURCE_LOCK_ENABLED", "false")
        config = AppConfig.from_file(str(config_file))
        assert config.resource_lock.enabled is False
