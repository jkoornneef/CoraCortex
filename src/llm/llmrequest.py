from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from src.llm.usage import TokenUsage, get_usage_store, usage_from_response

logger = logging.getLogger(__name__)


def _int_env(name: str, default: int) -> int:
    """Read *name* as a positive int, falling back to *default*.

    Used for the tunables below so a slow local backend can be accommodated
    without editing code and re-importing.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        logger.warning("%s=%r is not a number — using %d", name, raw, default)
        return default
    return value if value > 0 else default


# Default timeout for LLM API calls (seconds)
#
# 60 suits a hosted API, where a slow response is a red flag.  A local Ollama
# model doing long synthesis on CPU is not slow — it is working, and
# generating a few thousand tokens past 60s is normal.  Against a local
# backend the old fixed 60 turned every long answer into three consecutive
# timeouts and a visible error, which reads as "the model is broken" when in
# fact it would have finished.  Override with CORA_LLM_TIMEOUT.
_DEFAULT_TIMEOUT = _int_env("CORA_LLM_TIMEOUT", 60)

# Cold-load headroom for LOCAL providers.  Ollama unloads a model after
# ~5 minutes idle (server default keep_alive), and the next request pays a
# full reload — routinely past 60s on modest hardware.  A client timeout
# does not even cancel that work: Ollama keeps loading/generating the
# abandoned request while the retry competes with it for the same GPU.
# Observed live 2026-10-08: "how are we today?" hit the 60s timeout on the
# cold synthesis model, retried, and took ~2.5 minutes end-to-end.  The
# startup probes already allow 120s for exactly this reason
# (``model_profiles._PROBE_TIMEOUT``); the request path needs the same
# headroom.  Override with CORA_LLM_LOCAL_TIMEOUT.
_LOCAL_TIMEOUT = _int_env("CORA_LLM_LOCAL_TIMEOUT", 180)


def _default_timeout(provider: str) -> int:
    """Provider-aware default: local models get cold-load headroom.

    An explicit ``CORA_LLM_TIMEOUT`` wins over everything — it is the
    operator's single dial and must stay predictable.  Both env vars are
    read at *call* time: the module-level constants are frozen at import,
    which would make a runtime override silently do nothing.
    """
    if os.getenv("CORA_LLM_TIMEOUT"):
        return _int_env("CORA_LLM_TIMEOUT", _DEFAULT_TIMEOUT)
    if provider == "ollama":
        return _int_env("CORA_LLM_LOCAL_TIMEOUT", _LOCAL_TIMEOUT)
    return _DEFAULT_TIMEOUT
# Default retry attempts
_DEFAULT_MAX_RETRIES = _int_env("CORA_LLM_MAX_RETRIES", 3)
# Base delay for exponential backoff (seconds)
_DEFAULT_RETRY_DELAY = 1.0


def _is_retryable(exc: Exception) -> bool:
    """Whether *exc* is worth another attempt.

    Retryable: timeouts, connection errors, and 5xx / 429 — all transient
    conditions where the same request can succeed later.

    Not retryable: 4xx that is not a throttle.  ``openai`` raises
    ``APITimeoutError`` (a timeout) and ``APIStatusError`` (carrying
    ``status_code``) for the rest, so both shapes are checked without
    importing the SDK's exception classes here.

    Unknown exception types default to retryable: the pre-existing behaviour
    retried everything, so this must never turn a previously-recovered
    failure into a hard error.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if isinstance(status, int):
        # 408 Request Timeout and 429 Too Many Requests are 4xx but transient.
        if status in (408, 429):
            return True
        return status >= 500 or status < 400
    # No status code: a transport-level failure.  Timeouts and connection
    # resets live here and are the classic retryable case.  ``httpx`` gives us
    # the type name; fall back to matching on the class name so this does not
    # hard-depend on the HTTP stack in use.
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return True
    if any(token in name for token in
           ("connection", "connect", "network", "unavailable", "reset")):
        return True
    return True

# --- Configuration & Models ---

@dataclass
class ProviderConfig:
    base_url: str | None
    api_key: str
    default_model: str


def _built_in_providers() -> dict[str, ProviderConfig]:
    """Hardcoded fallback providers used when no AppConfig is available."""
    return {
        "ollama": ProviderConfig(
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            "ollama",
            os.getenv("OLLAMA_MODEL", "llama3.1"),
        ),
        "openai": ProviderConfig(
            None,
            os.getenv("OPENAI_API_KEY", ""),
            os.getenv("OPENAI_MODEL", "gpt-4o"),
        ),
    }


def _resolve_providers(
    provider_configs: dict[str, Any] | None = None,
) -> dict[str, ProviderConfig]:
    """Build the provider lookup from AppConfig providers or built-in defaults.

    Parameters
    ----------
    provider_configs:
        ``AppConfig.providers`` dict (name → ``LLMProviderConfig``).
        When *None*, falls back to the hardcoded built-in providers.
    """
    if provider_configs is None:
        return _built_in_providers()

    result: dict[str, ProviderConfig] = {}
    for name, cfg in provider_configs.items():
        # cfg is an LLMProviderConfig dataclass from src.config
        api_key = cfg.resolve_api_key() if hasattr(cfg, "resolve_api_key") else getattr(cfg, "api_key", "")
        result[name] = ProviderConfig(
            base_url=getattr(cfg, "base_url", "") or None,
            api_key=api_key,
            default_model=getattr(cfg, "default_model", ""),
        )
    return result

# --- Utilities ---

def load_prompt(path: str | Path, **tokens: str) -> str:
    """Reads a file and replaces #TOKEN#, %TOKEN%, or \bTOKEN\b with values."""
    template = Path(path).read_text(encoding="utf-8")

    # This regex matches #key#, %key%, or the key as a whole word
    def replace(match):
        raw = match.group(0)
        # Extract the core word from %word% or #word#
        key = raw.strip("%#")
        return tokens.get(key, raw)

    # Replace tokens
    pattern = re.compile(r"[%#][\w]+[%#]|\b" + "|".join(re.escape(k) for k in tokens) + r"\b")
    content = pattern.sub(replace, template)

    # Validation: Check for leftover #/% tokens
    if leftovers := re.findall(r"[%#][\w]+[%#]", content):
        raise KeyError(f"Unreplaced tokens in '{path}': {set(leftovers)}")
    
    return content

def load_attachments(paths: list[str | Path], ignore_missing: bool = True) -> list[dict]:
    """Loads images or text files as LLM-ready dictionary objects."""
    supported_images = {".png", ".jpg", ".jpeg", ".tiff", ".gif", ".webp"}
    attachments = []

    for path in (Path(p) for p in paths):
        if not path.exists():
            if ignore_missing: continue
            raise FileNotFoundError(f"Missing: {path}")

        ext = path.suffix.lower()
        
        if ext in supported_images:
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            b64_data = base64.b64encode(path.read_bytes()).decode("utf-8")
            attachments.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64_data}"}
            })
        else:
            try:
                attachments.append({"type": "text", "text": path.read_text(encoding="utf-8")})
            except UnicodeDecodeError:
                raise ValueError(f"Unsupported binary file: {path.name}")

    return attachments

# --- Text tool-call support (fallback for models without native tools) ---

def _parse_text_tool_call(content):
    """Parse a strict JSON tool envelope emitted as plain text.

    Some local models ignore the ``tools`` parameter and reply with a JSON
    object in ordinary content::

        {"tool_name": "load_skill", "arguments": {"name": "calculator"}}

    The *entire* content must parse to a dict whose keys are exactly
    ``tool_name`` and ``arguments``.  Partial JSON, extra keys, a non-dict
    payload, or a bare name are all rejected, so ordinary prose (and the
    ``format-response`` acknowledgement contract) is never mistaken for a
    tool call.

    Returns ``(name, arguments)`` or ``None``.
    """
    if not content:
        return None
    try:
        call = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or set(call) != {"tool_name", "arguments"}:
        return None
    name, arguments = call["tool_name"], call["arguments"]
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return name, arguments


def _dispatch_tool(name, arguments, handlers, *, time_awareness=True):
    """Look up a handler, call it, and return the tool-message content.

    With ``time_awareness`` off this is exactly the historical behaviour:
    dict results are JSON-encoded, string results are passed through
    untouched.  With it on, a ``_timing`` block is attached to the payload.
    """
    handler = handlers.get(name)
    if handler is None:
        return json.dumps({"error": f"No handler registered for tool '{name}'"})
    from src.clock import monotonic, now
    started = now()
    t0 = monotonic()
    try:
        result = handler(arguments)
    except Exception as exc:  # noqa: BLE001
        result = {"error": str(exc)}
    elapsed = monotonic() - t0
    if time_awareness:
        from src.llm.time_awareness import attach_timing
        result = attach_timing(
            name, result, started=started, elapsed_s=elapsed
        )
    return json.dumps(result) if not isinstance(result, str) else result


# ---------------------------------------------------------------------------
# Native /api/chat transport (plan Phase 4, TASK-030)
#
# Verified live 2026-10-09 (Ollama 0.40.0, RECON §4): the OpenAI-compat
# endpoint IGNORES ``options.num_ctx`` (a clean load with num_ctx=2048
# came back at the server default 32768), while the native
# ``/api/generate``/``/api/chat`` endpoints honor it.  Pinning context is
# therefore hybrid: a pinned ``num_ctx`` switches the call to the native
# transport; ``keep_alive`` and ``think`` ride either transport via
# ``extra_body`` (compat) or top-level fields (native).
#
# The accumulated ``messages`` list stays in OpenAI format internally —
# the native transport converts at the wire boundary only, in both
# directions, so the tool loop, text-tool parsing and llm_call's message
# bookkeeping are untouched.
# ---------------------------------------------------------------------------

class _NativeFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments   # JSON STRING — OpenAI shape


class _NativeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = _NativeFunction(name, arguments)


class _NativeMessage:
    """The OpenAI-shaped message ``_run_impl`` consumes.

    ``model_dump`` returns the dict that gets appended to the shared
    ``messages`` list — OpenAI format, so the next native request
    converts it again at the wire boundary.
    """

    def __init__(self, content: str, tool_calls: list[_NativeToolCall]):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_unset: bool = False) -> dict[str, Any]:
        del exclude_unset
        dump: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            dump["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in self.tool_calls
            ]
        return dump


class _NativeResponse:
    def __init__(self, message: _NativeMessage, usage: dict[str, int]):
        self.choices = [type("_C", (), {"message": message})()]
        self.usage = usage


def _native_base(base_url: str) -> str:
    """Strip the ``/v1`` compat suffix to reach the native API."""
    base = (base_url or "").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base


def _to_native_messages(messages: list) -> list[dict[str, Any]]:
    """Convert OpenAI-format messages to Ollama-native form.

    Two conversions matter:

    * assistant ``tool_calls`` — ``arguments`` goes from JSON string
      (OpenAI) to an object (native);
    * ``tool`` result messages — ``tool_call_id`` is meaningless natively,
      so the issuing call's name is looked up from the assistant message
      that made it and sent as ``tool_name``.
    """
    call_names: dict[str, str] = {}
    native: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        entry: dict[str, Any] = {
            "role": role,
            "content": message.get("content") or "",
        }
        if role == "assistant" and message.get("tool_calls"):
            tool_calls: list[dict[str, Any]] = []
            for index, tool in enumerate(message["tool_calls"]):
                function = (tool or {}).get("function") or {}
                name = str(function.get("name") or "")
                raw_args = function.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        arguments = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        arguments = {"_raw": raw_args}
                else:
                    arguments = raw_args if isinstance(raw_args, dict) else {}
                call_id = str((tool or {}).get("id") or f"call_{index}")
                call_names[call_id] = name
                tool_calls.append({"function": {"name": name, "arguments": arguments}})
            entry["tool_calls"] = tool_calls
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name = call_names.get(call_id)
            if name:
                entry["tool_name"] = name
        native.append(entry)
    return native


# --- Core Agent Class ---

class ChatAgent:
    def __init__(
        self,
        provider: str = "ollama",
        model: str | None = None,
        timeout: int | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        provider_configs: dict[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
    ):
        providers = _resolve_providers(provider_configs)
        conf = providers.get(provider)
        if not conf:
            available = ", ".join(sorted(providers)) or "(none)"
            raise ValueError(
                f"Unknown provider: {provider!r}. "
                f"Available: {available}. "
                f"Add it in app.yaml under providers:."
            )
        if provider == "openai" and not conf.api_key:
            raise ValueError("OPENAI_API_KEY not set.")

        self.client = OpenAI(
            base_url=conf.base_url,
            api_key=conf.api_key,
            # None means "provider-aware default" — local backends get
            # cold-load headroom, hosted ones stay at the tight default.
            timeout=float(_default_timeout(provider) if timeout is None else timeout),
            max_retries=0,  # we handle retries ourselves for finer control
        )
        self.model = model or conf.default_model
        #: Recorded so usage can be attributed to a provider.  Previously
        #: only the local ``provider`` argument was consulted, so a
        #: ChatAgent could not say which provider it was talking to — and
        #: an unpriced provider reports cost as *unknown* rather than $0.
        self.provider = provider
        # Plan-pinned per-request options (num_ctx / think / keep_alive),
        # carried from Resolution.options through RoutedModel (plan Phase 4).
        # Empty = unpinned = today's behavior, byte for byte (REQ-001).
        self._pinned = dict(options or {})
        self._base_url = conf.base_url or ""
        self.max_iterations = int(os.getenv("MAX_TOOL_ITERATIONS", "10"))
        self.max_retries = max_retries
        #: Tokens accumulated by the in-flight ``run()``.  ``calls == 0``
        #: means no provider request has succeeded in this turn.  Reset at
        #: the top of every turn; read by ``run``'s ``finally``.
        self._turn_usage = TokenUsage(reported=True, calls=0)

    def _build_payload(self, prompt: str, system: str | None, history: list, attachments: list) -> list:
        messages = [{"role": "system", "content": system}] if system else []
        messages.extend(history or [])
        
        if attachments:
            user_content = [{"type": "text", "text": prompt}] + attachments
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": prompt})
            
        return messages

    def run(
        self,
        prompt: str,
        system: str | None = None,
        history: list | None = None,
        attachments: list | None = None,
        tools: list | None = None,
        handlers: dict[str, Callable] | None = None,
        temperature: float = 0.2,
        text_tool_calls: bool = False,
        stop_after_tool_call: bool = False,
        time_awareness: bool = True,
        usage_scope: str = "",
        usage_label: str = "",
    ) -> tuple[str, list]:
        """Run one logical turn, recording its token usage.

        Returns ``(text, messages)`` exactly as before — the return
        contract is deliberately unchanged, because this method has six
        call sites and most discard anything extra.

        ``usage_scope`` names the *workflow instance* the spend belongs
        to, so a twenty-call orchestrator can be asked what it cost
        rather than only what the app has cost in total.  ``usage_label``
        is free-form and identifies the step.

        Accounting is a side channel (:mod:`src.llm.usage`) rather than a
        third return value so that it also captures the LLM wirings that
        never pass through ``llm_call`` — image enrichment, skill
        extraction, the analysis classifier.

        Usage is recorded even when the turn raises, as long as the
        provider answered at least once: a call that consumed tokens
        spent them whether or not the turn ultimately succeeded.  A turn
        that never reached the provider records nothing.
        """
        try:
            return self._run_impl(
                prompt,
                system=system,
                history=history,
                attachments=attachments,
                tools=tools,
                handlers=handlers,
                temperature=temperature,
                text_tool_calls=text_tool_calls,
                stop_after_tool_call=stop_after_tool_call,
                time_awareness=time_awareness,
                usage_scope=usage_scope,
                usage_label=usage_label,
            )
        finally:
            self._record_usage(usage_scope, usage_label)

    def _record_usage(self, scope: str, label: str) -> None:
        """Write this turn's accumulated usage to the process store."""
        # getattr, not attribute access: tests construct ChatAgent via
        # ``__new__`` and set only the fields they need, so ``_turn_usage``
        # may genuinely be absent.  A missing accumulator means nothing was
        # spent, which is exactly what ``calls == 0`` also means.
        usage = getattr(self, "_turn_usage", None)
        if usage is None or usage.calls == 0:
            return          # never reached the provider
        try:
            get_usage_store().record(
                usage,
                provider=self.provider,
                model=self.model,
                scope=scope or "",
                route=self.model,
                label=label or "",
            )
        except Exception:  # noqa: BLE001
            # Accounting must never break a turn.  A store that raised
            # (memory pressure, a bad price table) would otherwise take
            # down an otherwise-successful answer.
            logger.warning("Could not record LLM usage", exc_info=True)

    # -- Transports (plan Phase 4, TASK-030) -------------------------------

    def _use_native(self) -> bool:
        """Native transport only when pinning requires it.

        A pinned ``num_ctx`` is the trigger: the compat endpoint ignores
        it (RECON §4), so honoring REQ-004 means speaking ``/api/chat``.
        ``keep_alive``/``think`` alone do NOT switch — the compat
        endpoint handles those via ``extra_body`` and its message/tool
        shapes are the ones every consumer already speaks.
        """
        # getattr, not attribute access — the same contract as
        # ``_record_usage`` above: tests construct ChatAgent via ``__new__``
        # and set only the fields they need.  A partial agent has no
        # transport pins, so it takes the compat path, which is also the
        # path those tests mock.  Real agents always come from ``__init__``,
        # where all three fields are set.
        provider = getattr(self, "provider", "")
        base_url = getattr(self, "_base_url", "")
        pinned = getattr(self, "_pinned", None) or {}
        return bool(
            provider == "ollama"
            and base_url
            and pinned.get("num_ctx") is not None
        )

    def _compat_extra(self) -> dict[str, Any]:
        """Ollama-specific fields for the compat endpoint.

        ``num_ctx`` is deliberately absent — the server ignores it there,
        and sending it would pretend REQ-004 is satisfied when it is not.
        """
        pinned = getattr(self, "_pinned", None) or {}
        extra: dict[str, Any] = {}
        if pinned.get("keep_alive") is not None:
            extra["keep_alive"] = pinned["keep_alive"]
        if pinned.get("think") is not None:
            extra["think"] = pinned["think"]
        return extra

    def _native_create(
        self,
        messages: list,
        tools: list | None,
        temperature: float,
    ) -> "_NativeResponse":
        """One native ``/api/chat`` round-trip, OpenAI-shaped response.

        The request body is DETERMINISTIC for a given pinned option set —
        that is the no-reload invariant (REQ-004 / TASK-032): Ollama
        reloads a resident model when ``num_ctx`` changes between
        requests, so the same pins must produce identical options on
        every call.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _to_native_messages(messages),
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            # Native Ollama accepts OpenAI-style tool schemas unchanged.
            body["tools"] = tools
        num_ctx = self._pinned.get("num_ctx")
        if num_ctx is not None:
            body["options"]["num_ctx"] = int(num_ctx)
        if self._pinned.get("keep_alive") is not None:
            body["keep_alive"] = self._pinned["keep_alive"]
        if self._pinned.get("think") is not None:
            body["think"] = self._pinned["think"]

        url = f"{_native_base(self._base_url)}/api/chat"
        timeout = httpx.Timeout(float(self.client.timeout), connect=5.0)
        with httpx.Client(timeout=timeout) as http:
            resp = http.post(url, json=body)
            resp.raise_for_status()
            payload = resp.json()

        # Per-call provider stats (spec §7): the optimizer reads these
        # from the logs; the router's staleness watcher consumes them
        # later.  INFO, because a call is already a logged event (httpx).
        logger.info(
            "[ollama.native] %s load=%.1fms prefill=%stok/%.1fms "
            "decode=%stok/%.1fms ctx=%s",
            self.model,
            float(payload.get("load_duration") or 0) / 1e6,
            payload.get("prompt_eval_count"),
            float(payload.get("prompt_eval_duration") or 0) / 1e6,
            payload.get("eval_count"),
            float(payload.get("eval_duration") or 0) / 1e6,
            self._pinned.get("num_ctx"),
        )

        message = payload.get("message") or {}
        tool_calls: list[_NativeToolCall] = []
        for index, tool in enumerate(message.get("tool_calls") or []):
            function = (tool or {}).get("function") or {}
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments or {})
            tool_calls.append(_NativeToolCall(
                call_id=str((tool or {}).get("id") or f"call_{index}"),
                name=str(function.get("name") or ""),
                arguments=arguments,
            ))

        usage: dict[str, int] = {}
        if payload.get("prompt_eval_count") is not None:
            usage["prompt_tokens"] = int(payload["prompt_eval_count"])
        if payload.get("eval_count") is not None:
            usage["completion_tokens"] = int(payload["eval_count"])
        return _NativeResponse(
            _NativeMessage(str(message.get("content") or ""), tool_calls),
            usage,
        )

    def _run_impl(
        self,
        prompt: str,
        system: str | None = None,
        history: list | None = None,
        attachments: list | None = None,
        tools: list | None = None,
        handlers: dict[str, Callable] | None = None,
        temperature: float = 0.2,
        text_tool_calls: bool = False,
        stop_after_tool_call: bool = False,
        time_awareness: bool = True,
        usage_scope: str = "",
        usage_label: str = "",
    ) -> tuple[str, list]:
        messages = self._build_payload(prompt, system, history, attachments)
        # Reset per turn.  ``calls == 0`` is the "never reached the
        # provider" signal that stops ``run``'s ``finally`` from recording
        # an empty total for a turn that failed before any request.
        self._turn_usage = TokenUsage(reported=True, calls=0)

        for iteration in range(self.max_iterations):
            # Retry loop for API call resilience
            last_exc: Exception | None = None
            _t_call = time.monotonic()
            for attempt in range(self.max_retries):
                try:
                    if self._use_native():
                        response = self._native_create(messages, tools, temperature)
                    else:
                        extra = self._compat_extra()
                        response = self.client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            tools=tools,
                            tool_choice="auto" if tools else None,
                            temperature=temperature,
                            extra_body=extra or None,
                        )
                    break
                except Exception as exc:
                    last_exc = exc
                    # Not every failure is worth a retry.  A timeout means the
                    # request was fine and the backend was slow — retrying can
                    # genuinely help.  A 4xx that is not a timeout (bad
                    # request, unknown model, auth, context length) will fail
                    # identically every time, so retrying just spends
                    # max_retries x timeout seconds to reach the same error.
                    # Observed live 2026-10-05: a long local synthesis exceeded
                    # the timeout three times, and the log showed three
                    # identical warnings and no hint that the request itself
                    # was well-formed.
                    if not _is_retryable(exc):
                        logger.error(
                            "LLM call failed with a non-retryable error "
                            "(not retrying): %s", exc,
                        )
                        raise
                    if attempt < self.max_retries - 1:
                        delay = _DEFAULT_RETRY_DELAY * (2 ** attempt)
                        logger.warning(
                            "LLM call failed (attempt %d/%d), retrying in %.1fs: %s",
                            attempt + 1, self.max_retries, delay, exc,
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            "LLM call failed after %d attempts: %s",
                            self.max_retries, exc,
                        )
            else:
                raise last_exc  # type: ignore[misc]

            # Usage is read here, once, for the one call that actually
            # reached the provider.  Failed attempts below the retry
            # budget produced no billable response, so they contribute
            # nothing — counting them would inflate the total with calls
            # the provider never answered.
            #
            # Accumulated rather than assigned: a tool loop calls the
            # provider once per iteration, and all of them were spent.
            # Kept on ``self`` rather than as a local so ``run``'s
            # ``finally`` can record it no matter which exit fired.
            self._turn_usage = self._turn_usage + usage_from_response(response)
            _u = getattr(response, "usage", None)
            logger.info(
                "[llm] %s/%s %.1fs sent=%s prompt_tok=%s out_tok=%s",
                getattr(self, "provider", "?"), self.model,
                time.monotonic() - _t_call, getattr(self, "_pinned", None) or {},
                getattr(_u, "prompt_tokens", None), getattr(_u, "completion_tokens", None),
            )

            msg = response.choices[0].message
            messages.append(msg.model_dump(exclude_unset=True))

            if not msg.tool_calls:
                # No native tool call.  When text_tool_calls is enabled,
                # accept a strict JSON envelope emitted as plain text.
                if text_tool_calls:
                    text_call = _parse_text_tool_call(msg.content)
                    if text_call is not None:
                        if not handlers:
                            raise RuntimeError(
                                "Model requested a text tool call but no handlers provided."
                            )
                        fn_name, fn_args = text_call
                        result = _dispatch_tool(
                            fn_name, fn_args, handlers,
                            time_awareness=time_awareness,
                        )
                        if stop_after_tool_call:
                            return "", messages
                        # Feed the result back as a user-role message: a
                        # synthetic 'tool' message has no matching
                        # tool_call_id and is rejected by strict endpoints.
                        messages.append({
                            "role": "user",
                            "content": (
                                f"Tool result for {fn_name}: {result}\n"
                                "Continue the task using this result."
                            ),
                        })
                        continue
                return msg.content or "", messages

            if not handlers:
                raise RuntimeError("Tool calls requested but no handlers provided.")

            for tool in msg.tool_calls:
                func_name = tool.function.name
                try:
                    args = json.loads(tool.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    args = {}

                # Kept separate from _dispatch_tool rather than sharing it:
                # this path has its own "not found" wording, and folding the
                # two together would silently change that user-visible string.
                from src.clock import monotonic, now
                started = now()
                t0 = monotonic()
                try:
                    handler = handlers.get(func_name)
                    result = handler(args) if handler else f"Error: Tool {func_name} not found"
                    output = json.dumps(result) if not isinstance(result, str) else result
                except Exception as e:
                    result = {"error": str(e)}
                    output = json.dumps(result)

                # Timing is applied *after* the try, so that a bug in
                # attach_timing can never replace a real tool result with a
                # misleading error.  Timing is metadata, not behaviour.
                if time_awareness:
                    try:
                        from src.llm.time_awareness import attach_timing
                        result = attach_timing(
                            func_name, result,
                            started=started,
                            elapsed_s=monotonic() - t0,
                        )
                        output = json.dumps(result)
                    except Exception:  # noqa: BLE001
                        pass  # keep the untimed result

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool.id,
                    "content": output
                })

            if stop_after_tool_call:
                return "", messages

        raise RuntimeError("Maximum tool iterations reached.")

# --- Simple Entry Points ---

def run_prompt(user_message: str, **kwargs) -> str:
    agent = ChatAgent(
        provider=kwargs.pop("provider", "ollama"),
        model=kwargs.pop("model", None),
        timeout=kwargs.pop("timeout", None),  # None = provider-aware default
        max_retries=kwargs.pop("max_retries", _DEFAULT_MAX_RETRIES),
    )
    answer, _ = agent.run(user_message, **kwargs)
    return answer

def run_turn(user_message: str, **kwargs) -> tuple[str, list]:
    agent = ChatAgent(
        provider=kwargs.pop("provider", "ollama"),
        model=kwargs.pop("model", None),
        timeout=kwargs.pop("timeout", None),  # None = provider-aware default
        max_retries=kwargs.pop("max_retries", _DEFAULT_MAX_RETRIES),
    )
    return agent.run(user_message, **kwargs)
