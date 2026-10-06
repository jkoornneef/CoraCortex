"""Tests for structured logging and credential redaction."""

import logging

from src.logging_config import CredentialRedactor, JSONFormatter, setup_logging


class TestCredentialRedactor:
    def setup_method(self):
        self.redactor = CredentialRedactor()

    def _make_record(self, msg: str) -> logging.LogRecord:
        return logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg=msg, args=None, exc_info=None,
        )

    def test_redacts_api_key_assignment(self):
        record = self._make_record('api_key="sk-proj-abc123def456ghi789"')
        self.redactor.filter(record)
        assert "sk-proj" not in record.msg
        assert "REDACTED" in record.msg

    def test_redacts_bearer_token(self):
        record = self._make_record("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc123def456ghi789")
        self.redactor.filter(record)
        assert "eyJhbGci" not in record.msg
        assert "REDACTED" in record.msg

    def test_redacts_ocp_subscription_key(self):
        record = self._make_record("Ocp-Apim-Subscription-Key: abcdef1234567890abcd")
        self.redactor.filter(record)
        assert "abcdef123456" not in record.msg
        assert "REDACTED" in record.msg

    def test_redacts_password_in_url(self):
        record = self._make_record("Connecting to postgres://admin:supersecret123@localhost/db")
        self.redactor.filter(record)
        assert "supersecret123" not in record.msg
        assert "REDACTED" in record.msg

    def test_does_not_redact_short_strings(self):
        record = self._make_record('api_key="short"')
        self.redactor.filter(record)
        assert "short" in record.msg

    def test_does_not_redact_normal_messages(self):
        record = self._make_record("Processing 42 documents from OneNote")
        self.redactor.filter(record)
        assert record.msg == "Processing 42 documents from OneNote"

    def test_redacts_in_format_args(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Key is %s",
            args=('api_key="sk-proj-abc123def456ghi789jkl"',),
            exc_info=None,
        )
        self.redactor.filter(record)
        # The args tuple should have the redacted value
        assert "sk-proj" not in str(record.args)

    def test_preserves_non_string_args(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Found %d results",
            args=(42,),
            exc_info=None,
        )
        self.redactor.filter(record)
        assert record.args == (42,)


class TestJSONFormatter:
    def test_format_includes_expected_keys(self):
        import json

        formatter = JSONFormatter(datefmt="%Y-%m-%d %H:%M:%S")
        record = logging.LogRecord(
            name="test.module", level=logging.INFO, pathname="test.py",
            lineno=42, msg="Hello world", args=None, exc_info=None,
        )
        record.funcName = "test_func"
        output = formatter.format(record)
        data = json.loads(output)

        assert data["levelname"] == "INFO"
        assert data["name"] == "test.module"
        assert data["message"] == "Hello world"
        assert data["filename"] == "test.py"
        assert data["lineno"] == 42
        assert data["funcName"] == "test_func"

    def test_format_with_exception(self):
        import json

        formatter = JSONFormatter(datefmt="%Y-%m-%d %H:%M:%S")
        try:
            raise ValueError("boom")
        except ValueError:
            import sys
            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="test.py",
            lineno=1, msg="Error occurred", args=None, exc_info=exc_info,
        )
        output = formatter.format(record)
        data = json.loads(output)

        assert "exception" in data
        assert "boom" in data["exception"]


class TestSetupLogging:
    def test_setup_configures_root_logger(self):
        setup_logging(level="DEBUG", json_format=False)
        root = logging.getLogger()
        assert root.level == logging.DEBUG
        assert len(root.handlers) >= 1

    def test_redactor_is_attached(self):
        setup_logging(level="INFO")
        root = logging.getLogger()
        # At least one handler should have the redactor filter
        has_redactor = any(
            any(isinstance(f, CredentialRedactor) for f in h.filters)
            for h in root.handlers
        )
        assert has_redactor

    def test_apscheduler_info_is_suppressed(self):
        """APScheduler's job-tick INFO must not drown the app's own traces.

        "Orchestrator Checkins … executed successfully" every 10s is pure
        noise on the console; it must not cost us the ability to read the
        app's INFO-level decision logs.
        """
        setup_logging(level="INFO")

        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        capture = _Capture()
        logging.getLogger().addHandler(capture)
        try:
            logging.getLogger("apscheduler.executors.default").info(
                "Running job \"System Event Tick\""
            )
            logging.getLogger(
                "src.plugins.orchestrators.shopping.coordinator"
            ).info("Shopping coordinator turn: phase=understanding")
        finally:
            logging.getLogger().removeHandler(capture)

        names = [r.name for r in records]
        # The app's own trace arrives untouched…
        assert "src.plugins.orchestrators.shopping.coordinator" in names
        # …while APScheduler's job-tick spam does not.
        assert not any(n.startswith("apscheduler") for n in names)
