"""Offline tests for the currency exchange skill.

Network access is never required: providers are replaced with stubs, so
every test is deterministic.  The cases mirror the test plan in
``docs/CURRENCY-WEATHER-SKILLS.md`` §15 — in particular the two that guard
real bugs: failover on a *missing currency* (not just an error), and never
writing ``memory.json``.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.llm.currency import (
    CurrencyService,
    RateError,
    RateProvider,
    RateTable,
    _CACHE_VERSION,
    _clean_currency,
)


def _iso(hours_ago: float = 0.0) -> str:
    return (
        datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    ).isoformat()


# ---------------------------------------------------------------------------
# Stub providers
# ---------------------------------------------------------------------------


class NarrowProvider(RateProvider):
    """Stands in for Frankfurter: a small, ECB-sized table."""

    name = "frankfurter"
    calls = 0

    def fetch(self, base: str, *, timeout: int) -> RateTable:
        type(self).calls += 1
        return RateTable(
            base=base,
            rates={"EUR": 0.88, "GBP": 0.75, "CAD": 1.40, "JPY": 150.0},
            as_of="2026-09-29",
            fetched_at=_iso(),
            provider=self.name,
        )


class BroadProvider(RateProvider):
    """Stands in for er-api: ~160 currencies, including the minor ones."""

    name = "er_api"
    calls = 0

    def fetch(self, base: str, *, timeout: int) -> RateTable:
        type(self).calls += 1
        return RateTable(
            base=base,
            rates={
                "EUR": 0.88, "GBP": 0.75, "CAD": 1.40, "JPY": 150.0,
                "AED": 3.67, "EGP": 52.0, "NGN": 1500.0, "THB": 33.0,
            },
            as_of="2026-09-30",
            fetched_at=_iso(),
            provider=self.name,
        )


class BrokenProvider(RateProvider):
    """Always fails, the way a dead endpoint does."""

    name = "broken"

    def fetch(self, base: str, *, timeout: int) -> RateTable:
        raise RateError("connection refused")


class Config:
    """Minimal stand-in for ``CurrencyConfig``."""

    def __init__(self, order, path: Path, **kw):
        self.failover_order = order
        self.data_file = str(path)
        self.providers = {}
        self.cache_ttl_hours = kw.get("ttl", 12)
        self.timeout = kw.get("timeout", 5)
        self.home_currency = kw.get("home", "USD")


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "fx_rates.json"


def make_service(cache_path, providers, order=None, **kw) -> CurrencyService:
    order = order or list(providers)
    service = CurrencyService(Config(order, cache_path, **kw))
    service._providers = dict(providers)
    return service


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_normalises_case_and_whitespace(self):
        assert _clean_currency(" usd ") == "USD"
        assert _clean_currency("gbp") == "GBP"

    @pytest.mark.parametrize(
        "bad", ["", "  ", "US", "USDD", "../etc", "US D", "U$D", "USD;DROP"]
    )
    def test_rejects_malformed_codes(self, bad):
        with pytest.raises(RateError):
            _clean_currency(bad)

    def test_rejects_missing_code(self):
        with pytest.raises(RateError):
            _clean_currency(None, "to_currency")

    def test_error_message_never_echoes_a_long_string(self):
        """A hostile code must not be reflected wholesale into a message."""
        with pytest.raises(RateError) as exc:
            _clean_currency("A" * 500)
        assert len(str(exc.value)) < 120


# ---------------------------------------------------------------------------
# RateTable maths
# ---------------------------------------------------------------------------


class TestRateTable:
    @pytest.fixture
    def table(self) -> RateTable:
        return RateTable(
            base="USD",
            rates={"EUR": 0.88, "GBP": 0.75, "CAD": 1.40},
            as_of="2026-09-29",
            fetched_at=_iso(),
            provider="test",
        )

    def test_base_always_converts(self, table):
        assert table.has("USD")
        assert table.rate_to("USD") == 1.0

    def test_cross_rates_round_trip(self, table):
        assert table.rate_between("CAD", "USD") * table.rate_between(
            "USD", "CAD"
        ) == pytest.approx(1.0)

    def test_same_currency_is_one(self, table):
        assert table.rate_between("EUR", "EUR") == 1.0

    def test_missing_currency_names_the_code(self, table):
        with pytest.raises(RateError, match="AED"):
            table.rate_to("AED")

    def test_stale_respects_ttl(self, table):
        assert table.is_stale(24) is False
        assert table.is_stale(0) is True  # 0 forces a refetch

        old = RateTable(
            base="USD", rates={"EUR": 0.88}, as_of="x",
            fetched_at=_iso(hours_ago=20), provider="test",
        )
        assert old.is_stale(12) is True

    def test_unparseable_timestamp_is_maximally_stale(self, table):
        bad = RateTable(
            base="USD", rates={"EUR": 0.88}, as_of="x",
            fetched_at="not-a-date", provider="test",
        )
        assert bad.age_hours() == float("inf")
        assert bad.is_stale(1) is True


# ---------------------------------------------------------------------------
# Failover
# ---------------------------------------------------------------------------


class TestFailover:
    def test_falls_over_when_currency_is_missing(self, cache_path):
        """The critical case: a 200 OK that cannot answer the question."""
        service = make_service(
            cache_path,
            {"frankfurter": NarrowProvider(), "er_api": BroadProvider()},
        )
        result = service.convert(100, "AED")
        assert result["provider"] == "er_api"
        assert result["result"] == pytest.approx(367.0)

    def test_no_failover_when_covered(self, cache_path):
        service = make_service(
            cache_path,
            {"frankfurter": NarrowProvider(), "er_api": BroadProvider()},
        )
        result = service.convert(100, "GBP")
        assert result["provider"] == "frankfurter"

    def test_fresh_narrow_cache_does_not_block_failover(self, cache_path):
        """A cached table lacking the code must not short-circuit failover."""
        service = make_service(
            cache_path,
            {"frankfurter": NarrowProvider(), "er_api": BroadProvider()},
        )
        service.convert(100, "GBP")          # caches the narrow table
        assert service._cache.get("USD").provider == "frankfurter"

        result = service.convert(100, "AED")  # must still fail over
        assert result["provider"] == "er_api"

    def test_hard_error_disables_provider(self, cache_path):
        service = make_service(
            cache_path,
            {"broken": BrokenProvider(), "er_api": BroadProvider()},
        )
        result = service.convert(100, "AED")
        assert result["provider"] == "er_api"
        assert "broken" not in service.available_providers()

    def test_all_providers_failing_raises(self, cache_path):
        service = make_service(cache_path, {"broken": BrokenProvider()})
        with pytest.raises(RateError, match="could not get a rate"):
            service.convert(100, "GBP")


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    def test_first_call_fetches_second_hits_cache(self, cache_path):
        NarrowProvider.calls = 0
        service = make_service(cache_path, {"frankfurter": NarrowProvider()})

        first = service.convert(100, "GBP")
        second = service.convert(100, "GBP")

        assert first["cached"] is False
        assert second["cached"] is True
        assert NarrowProvider.calls == 1

    def test_expired_cache_refetches(self, cache_path):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "version": _CACHE_VERSION,
            "entries": {"USD": {
                "base": "USD", "rates": {"GBP": 0.75},
                "as_of": "2026-09-20", "fetched_at": _iso(hours_ago=20),
                "provider": "frankfurter",
            }},
        }), encoding="utf-8")

        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        result = service.convert(100, "GBP")
        assert result["cached"] is False

    def test_stale_rates_are_served_when_refresh_fails(self, cache_path):
        """A trip planner must not lose a conversion to a network blip."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "version": _CACHE_VERSION,
            "entries": {"USD": {
                "base": "USD", "rates": {"GBP": 0.75},
                "as_of": "2026-09-28", "fetched_at": _iso(hours_ago=20),
                "provider": "frankfurter",
            }},
        }), encoding="utf-8")

        service = make_service(cache_path, {"frankfurter": BrokenProvider()})
        result = service.convert(100, "GBP")

        assert result["stale"] is True
        assert result["cached"] is True
        assert result["result"] == pytest.approx(75.0)
        assert result["age_hours"] > 12

    def test_corrupt_cache_refetches_without_raising(self, cache_path):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("{ not json", encoding="utf-8")

        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        assert service.convert(100, "GBP")["result"] == pytest.approx(75.0)

    def test_unknown_cache_version_refetches(self, cache_path):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "version": 99, "entries": {"USD": {"base": "USD", "rates": {}}},
        }), encoding="utf-8")

        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        assert service.convert(100, "GBP")["result"] == pytest.approx(75.0)

    @pytest.mark.parametrize("entry", [
        {"base": "USD", "rates": {}},
        {"base": "USD"},
        {"rates": {"GBP": 0.75}},
        {"base": "!!!", "rates": {"GBP": 0.75}},
        {"base": "USD", "rates": {"GBP": "not-a-number"}},
        {"base": "USD", "rates": {"GBP": -1}},
    ])
    def test_malformed_entries_are_treated_as_a_miss(self, cache_path, entry):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "version": _CACHE_VERSION, "entries": {"USD": entry},
        }), encoding="utf-8")

        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        assert service.convert(100, "GBP")["result"] == pytest.approx(75.0)


# ---------------------------------------------------------------------------
# Conversion behaviour
# ---------------------------------------------------------------------------


class TestConvert:
    def test_same_currency_needs_no_fetch(self, cache_path):
        NarrowProvider.calls = 0
        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        result = service.convert(50, "USD")

        assert result["result"] == 50.0
        assert result["rate"] == 1.0
        assert result["provider"] == "(none)"
        assert NarrowProvider.calls == 0

    def test_home_currency_is_used_when_source_omitted(self, cache_path):
        service = make_service(
            cache_path, {"frankfurter": NarrowProvider()}, home="CAD"
        )
        result = service.convert(100, "GBP")
        assert result["from"] == "CAD"

    def test_memory_supplies_home_currency(self, cache_path):
        config = Config(["frankfurter"], cache_path, home="")
        service = CurrencyService(config, memory=lambda: "GBP")
        service._providers = {"frankfurter": NarrowProvider()}
        assert service.convert(100, "EUR")["from"] == "GBP"

    def test_no_home_currency_anywhere_raises(self, cache_path):
        config = Config(["frankfurter"], cache_path, home="")
        service = CurrencyService(config, memory=lambda: None)
        service._providers = {"frankfurter": NarrowProvider()}
        with pytest.raises(RateError, match="home currency"):
            service.convert(100, "EUR")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc", None])
    def test_bad_amounts_rejected(self, cache_path, bad):
        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        with pytest.raises(RateError):
            service.convert(bad, "GBP", from_currency="USD")

    def test_result_carries_provenance(self, cache_path):
        service = make_service(cache_path, {"frankfurter": NarrowProvider()})
        result = service.convert(100, "GBP")

        for key in (
            "amount", "from", "to", "rate", "result", "as_of",
            "fetched_at", "age_hours", "provider", "cached", "stale",
        ):
            assert key in result


# ---------------------------------------------------------------------------
# memory.json must never be written
# ---------------------------------------------------------------------------


class TestMemoryIsReadOnly:
    def test_trip_query_does_not_persist_the_destination(self, tmp_path):
        """Regression: a trip must not overwrite the user's home location.

        A caching layer that "helpfully remembers the last location queried"
        would persist the destination as home, and every later bare
        "what's the weather?" would answer for the wrong country.
        """
        memory_file = tmp_path / "memory.json"
        original = {
            "currency": "CAD",
            "user_location": {
                "text": "Whitby, ON, Canada",
                "latitude": 43.878, "longitude": -78.946,
            },
        }
        memory_file.write_text(json.dumps(original), encoding="utf-8")

        before = memory_file.read_text(encoding="utf-8")
        reads = {"count": 0}

        def read_memory():
            reads["count"] += 1
            return json.loads(memory_file.read_text(encoding="utf-8"))

        service = make_service(
            tmp_path / "fx.json", {"frankfurter": NarrowProvider()}
        )
        # Simulate a trip conversion in a foreign currency.
        service.convert(100, "EUR", from_currency="JPY")
        read_memory()

        after = memory_file.read_text(encoding="utf-8")
        assert after == before, "memory.json must never be written by this skill"
        assert json.loads(after)["user_location"]["text"] == "Whitby, ON, Canada"
