"""A small asynchronous SpicyAPI client built on aiohttp, which ComfyUI already ships.

It covers only what the nodes need: the model catalogue, quotes, task creation and polling,
uploads, downloads and chat completions. The contract it follows is the same one the official
Python SDK (``pip install spicyapi``) implements; the SDK is not a dependency because it needs
Python 3.11 while ComfyUI still supports 3.10, and because a custom node that installs nothing
is one that cannot break somebody's environment.
"""

from __future__ import annotations

import asyncio
import contextlib
import email.utils
import json
import math
import os
import random
import tempfile
import threading
import time
import urllib.parse
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import timezone
from pathlib import Path
from typing import Any

import aiohttp

from . import VERSION

USER_AGENT = f"SpicyAPI-ComfyUI/{VERSION}"
REQUEST_TIMEOUT_SECONDS = 30.0
UPLOAD_TIMEOUT_SECONDS = 600.0
DOWNLOAD_TIMEOUT_SECONDS = 900.0
MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 256 * 1024
DOWNLOAD_CHUNK_BYTES = 256 * 1024
SHARED_CONNECTOR_LIMIT = 32
SHARED_KEEPALIVE_TIMEOUT = 60.0

RETRYABLE_HTTP = frozenset({408, 429, 500, 502, 503, 504})
RETRYABLE_CODES = frozenset({429, 500, 50301})
# 50302 rides on a 503 but resending under the same Idempotency-Key only replays the recorded
# failure, so it is checked before the status code.
NON_RETRYABLE_CODES = frozenset({50302})
MAX_RETRIES = 3

TERMINAL_STATES = frozenset({"succeeded", "failed", "canceled", "expired"})
ACTIVE_STATES = frozenset({"queued", "running"})

CONSOLE_KEYS = "https://spicyapi.ai/console/keys"
CONSOLE_LOGS = "https://spicyapi.ai/console/logs"
CONSOLE_BILLING = "https://spicyapi.ai/console/billing"

# What to do about a business code. Branch on the code, never on the message: messages follow
# the account's API error language, codes never change. 402 and 403 are never retried: nothing
# about them changes until somebody acts on them.
RECOVERY_BY_CODE: Mapping[int, str] = {
    403: (
        "This API key lacks the permission for this request, or the account cannot call the API right now. "
        f"Check both at {CONSOLE_KEYS}; adding funds does not help."
    ),
    40003: "The uploaded file did not match its upload ticket. Run the node again to re-upload it.",
    40004: (
        "No deployment serves this parameter combination. Change the parameter named in the "
        "message, or pick another model."
    ),
    40201: f"Add funds at {CONSOLE_BILLING}, then run the node again.",
    40202: (
        "A spending limit on this API key or its workspace has been reached. Raise it in the console, or wait "
        "until a daily or monthly limit resets; adding funds does not help."
    ),
    40301: f"Allow this model on the key at {CONSOLE_KEYS}, or use another key.",
    40302: (
        "This machine's IP address is not on the API key's allowlist. Change the allowlist at "
        f"{CONSOLE_KEYS}, or use another key."
    ),
    40303: "SpicyAPI does not serve the region this request came from. Another key or model does not change that.",
    40309: "Confirm in your SpicyAPI account that you are at least 18 years old, then run the node again.",
    40310: (
        "Your SpicyAPI account has not verified its email address yet. Open the verification "
        "link sent at sign-up, then run the node again."
    ),
    40901: "The price changed before the task was created. Run the node again to accept the new price.",
    50301: "This model has no usable deployment right now. Try again later or pick another model.",
    50302: "The generation failed upstream and was refunded. Run the node again.",
}

# The error codes of the OpenAI-compatible surface, with the numeric code that means the same. A code
# that is not listed here is the specific reason of a refusal, such as ``minor_safety``.
COMPAT_CODES: Mapping[str, int | None] = {
    "insufficient_balance": 40201,
    "spend_cap_exceeded": 40202,
    "model_not_allowed": 40301,
    "ip_not_allowed": 40302,
    "region_blocked": 40303,
    "price_changed": 40901,
    "concurrency_limit_exceeded": 42901,
    "unsupported_parameter": 40004,
    "file_content_mismatch": 40003,
    "upstream_failed": 50302,
    "invalid_api_key": None,
    "invalid_request": None,
    "not_found": None,
    "conflict": None,
    "payload_too_large": None,
    "rate_limit_exceeded": None,
    "model_unavailable": None,
    "internal_error": None,
}

# File storage answers for itself: its 403 is about a signed link, not about the API key.
STORAGE_REFUSED = ". The file storage refused the signed link, which is short-lived; your API key is fine"

InterruptCheck = Callable[[], None]

# Shared aiohttp sessions keyed by event loop identity so nodes, routes and catalogue calls reuse
# one keep-alive TCP pool per running loop while cleanly dropping sessions from closed loops.
_SHARED_SESSIONS_LOCK = threading.Lock()
_SHARED_SESSIONS: dict[int, tuple[weakref.ref[asyncio.AbstractEventLoop], aiohttp.ClientSession]] = {}


def _new_session() -> aiohttp.ClientSession:
    # trust_env makes HTTPS_PROXY and friends work, which is how most people behind a corporate or
    # regional proxy reach the API at all.
    connector = aiohttp.TCPConnector(limit=SHARED_CONNECTOR_LIMIT, keepalive_timeout=SHARED_KEEPALIVE_TIMEOUT)
    return aiohttp.ClientSession(connector=connector, trust_env=True, headers={"User-Agent": USER_AGENT})


def _prune_shared_sessions_locked() -> None:
    stale_keys: list[int] = []
    for loop_id, (loop_ref, session) in _SHARED_SESSIONS.items():
        loop = loop_ref()
        if loop is None or loop.is_closed() or session.closed:
            stale_keys.append(loop_id)
    for loop_id in stale_keys:
        _SHARED_SESSIONS.pop(loop_id, None)


def get_shared_session() -> aiohttp.ClientSession:
    """Return the pooled aiohttp session for the current running event loop."""
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    with _SHARED_SESSIONS_LOCK:
        _prune_shared_sessions_locked()
        entry = _SHARED_SESSIONS.get(loop_id)
        if entry is not None:
            loop_ref, session = entry
            if loop_ref() is loop and not loop.is_closed() and not session.closed:
                return session
        session = _new_session()
        _SHARED_SESSIONS[loop_id] = (weakref.ref(loop), session)
        return session


async def close_shared_session(loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Close and detach the shared session for the given (or current running) event loop."""
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
    loop_id = id(loop)
    session: aiohttp.ClientSession | None = None
    with _SHARED_SESSIONS_LOCK:
        _prune_shared_sessions_locked()
        entry = _SHARED_SESSIONS.pop(loop_id, None)
        if entry is not None and entry[0]() is loop:
            session = entry[1]
    if session is not None and not session.closed:
        await session.close()


class SpicyApiError(RuntimeError):
    """An HTTP, envelope or network failure, with the fields support asks for.

    ``maybe_accepted`` is True when it is unknown whether the request was carried out: no answer
    came, or the answer was not SpicyAPI's own refusal. ``reason`` is the machine-readable reason of
    a refusal. ``task_id`` or ``workflow_id`` names what was created, and ``idempotency_key`` is the
    key it was sent under. ``note`` says what the failure means for the run that it ended, and
    ``lead`` what to do before anything else; it comes first in the text.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int = 0,
        code: int | None = None,
        request_id: str = "",
        retry_after: float | None = None,
        maybe_accepted: bool = False,
        reason: str = "",
        task_id: str = "",
        workflow_id: str = "",
        idempotency_key: str = "",
        note: str = "",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.retry_after = retry_after
        self.maybe_accepted = maybe_accepted
        self.reason = reason
        self.task_id = task_id
        self.workflow_id = workflow_id
        self.idempotency_key = idempotency_key
        self.note = note
        self.lead = ""

    @property
    def recovery(self) -> str:
        if self.code == 403 and self.reason:
            return ""  # the message names a more specific reason than a missing permission
        return RECOVERY_BY_CODE.get(self.code or 0, "")

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.recovery:
            parts.append(self.recovery)
        if self.note:
            parts.append(self.note)
        if self.reason:
            parts.append(f"(reason {self.reason})")
        if self.request_id:
            parts.append(f"(request_id {self.request_id})")
        # A message may end without a full stop; what follows it is a new sentence.
        text = f"{self.lead} SpicyAPI answered: {parts[0]}" if self.lead else parts[0]
        for part in parts[1:]:
            text += f"{'' if part.startswith('(') or text.endswith(('.', '!', '?')) else '.'} {part}"
        return text


class SpicyNotDelivered(SpicyApiError, ValueError):
    """The task succeeded, and was charged, but its result could not be read or saved here."""


class SpicyTaskFailed(RuntimeError):
    """The task reached a terminal state other than succeeded."""

    def __init__(self, task: Mapping[str, Any]) -> None:
        self.task = dict(task)
        self.task_id = str(task.get("taskId") or "")
        self.reason = str(task.get("errorReason") or "")
        self.idempotency_key = ""
        state = task.get("state")
        code = task.get("errorCode") or state
        message = task.get("errorMessage") or f"the task ended as {state}"
        hint = ""
        if code == "content_rejected":
            hint = (
                " The model declined this request. Unless the model page says refusals are billed, nothing was charged."
            )
        reason = f" (reason {self.reason})" if self.reason else ""
        super().__init__(f"{code}: {message}{hint}{reason} (task {task.get('taskId')})")


class SpicyWorkflowFailed(RuntimeError):
    """A managed workflow reached a terminal state other than succeeded."""

    def __init__(self, workflow: Mapping[str, Any]) -> None:
        self.workflow = dict(workflow)
        self.workflow_id = str(workflow.get("workflowId") or "")
        self.idempotency_key = ""
        state = workflow.get("state")
        code = workflow.get("errorCode") or state
        message = workflow.get("errorMessage") or f"the workflow ended as {state}"
        hint = ""
        if code == "content_rejected":
            hint = (
                " The model declined this request. Unexecuted steps are not charged and failed steps are refunded."
            )
        super().__init__(f"{code}: {message}{hint} (workflow {workflow.get('workflowId')})")


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header given either as delay-seconds or an HTTP-date."""
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        pass
    else:
        if math.isnan(seconds) or math.isinf(seconds):
            return None
        return max(0.0, seconds)
    try:
        target = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if target is None:
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    return max(0.0, target.timestamp() - time.time())


def _retry_after_with_jitter(retry_after: float) -> float:
    return max(0.0, retry_after) * (1.0 + random.uniform(0.0, 0.2))


def _retry_delay(attempt: int, retry_after: float | None) -> float:
    exponential = min(0.5 * (2**attempt), 8.0) * (0.8 + random.random() * 0.4)
    if retry_after is not None:
        return max(exponential, _retry_after_with_jitter(retry_after))
    return exponential


def _poll_delay(interval: float, retry_after: float | None = None) -> float:
    if retry_after is not None:
        return max(interval, _retry_after_with_jitter(retry_after))
    return interval * random.uniform(0.8, 1.2)


def _extract_error_code(parsed: Mapping[str, Any]) -> int | None:
    """Extract a numeric SpicyAPI error code from either an envelope or an OpenAI error object."""
    candidates: list[Any] = [parsed.get("code")]
    error = parsed.get("error")
    if isinstance(error, Mapping):
        candidates.append(error.get("code"))
    for raw in candidates:
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
        if isinstance(raw, str) and raw in COMPAT_CODES:
            return COMPAT_CODES[raw]
    return None


def _is_envelope(parsed: Any) -> bool:
    """Whether an error body is SpicyAPI's own envelope. A ``code`` alone is not enough: a proxy in
    between may answer ``{"code": 400, "message": "Bad Request"}`` without passing anything on."""
    if not isinstance(parsed, dict) or isinstance(parsed.get("code"), bool) or not isinstance(parsed.get("code"), int):
        return False
    return all(isinstance(parsed.get(name), str) and parsed[name] for name in ("msg", "request_id"))


def _is_compat_error(parsed: Any) -> bool:
    """The same for the OpenAI-compatible surface, which always names a type and a code."""
    error = parsed.get("error") if isinstance(parsed, dict) else None
    return isinstance(error, dict) and all(error.get(name) for name in ("message", "type", "code"))


def _is_refusal(status: int, code: int | None, retry_after: float | None) -> bool:
    """Whether SpicyAPI's own answer settles the attempt it answers: nothing was created by it.

    50301 found no deployment to run on, and 50302 ended with a refund. Any other 5xx, and a 408,
    can also be an answer that got lost after the work was done. A 409 with Retry-After says that an
    earlier request under the same key is still being worked on, so its task may be about to exist.
    """
    if status == 409 and retry_after is not None:
        return False
    return (400 <= status < 500 and status != 408) or code in (50301, 50302)


def _created_ids(status: int, headers: Mapping[str, str]) -> dict[str, str]:
    """The task or workflow that an accepted request created, which its headers name as well.

    Only a 2xx answer is believed: others can carry the ID of a task that was refused or refunded.
    """
    if not 200 <= status < 300:
        return {}
    location = urllib.parse.urlsplit(headers.get("Location") or "")
    task_id = (urllib.parse.parse_qs(location.query).get("taskId") or [""])[0] or headers.get("X-Spicy-Task-Id") or ""
    _, found, workflow_id = location.path.partition("/workflows/")
    ids = {"task_id": task_id, "workflow_id": urllib.parse.unquote(workflow_id) if found else ""}
    return {name: value for name, value in ids.items() if value}


def _reason(data: Any) -> str:
    reason = data.get("reason") if isinstance(data, Mapping) else None
    return reason if isinstance(reason, str) else ""


def _chat_error_from_body(
    parsed: Mapping[str, Any],
    *,
    status: int,
    fallback_request_id: str = "",
    retry_after: float | None = None,
    maybe_accepted: bool = False,
) -> SpicyApiError:
    error = parsed.get("error") if isinstance(parsed, Mapping) else None
    code = _extract_error_code(parsed)
    raw_code = error.get("code") if isinstance(error, Mapping) else None
    reason = raw_code if code is None and isinstance(raw_code, str) and raw_code not in COMPAT_CODES else ""
    message = None
    if isinstance(error, Mapping):
        raw_message = error.get("message")
        if isinstance(raw_message, str) and raw_message:
            message = raw_message
    if not message:
        raw_msg = parsed.get("msg") if isinstance(parsed, Mapping) else None
        if isinstance(raw_msg, str) and raw_msg:
            message = raw_msg
    request_id = str((parsed.get("request_id") if isinstance(parsed, Mapping) else None) or fallback_request_id or "")
    return SpicyApiError(
        message or f"chat request failed with HTTP {status}",
        status=status,
        code=code,
        request_id=request_id,
        retry_after=retry_after,
        maybe_accepted=maybe_accepted,
        reason=reason,
    )


async def _read_capped(response: aiohttp.ClientResponse, limit: int) -> bytes:
    if response.content_length is not None and response.content_length > limit:
        raise SpicyApiError(f"response body exceeded the local limit of {limit} bytes")
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(DOWNLOAD_CHUNK_BYTES):
        total += len(chunk)
        if total > limit:
            raise SpicyApiError(f"response body exceeded the local limit of {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _sse_data_is_complete(lines: list[str]) -> bool:
    if not lines:
        return False
    joined = "\n".join(lines).strip()
    if joined == "[DONE]":
        return True
    try:
        json.loads(joined)
        return True
    except ValueError:
        return False


async def _read_chat_sse(
    response: aiohttp.ClientResponse,
    *,
    interrupt_check: InterruptCheck | None,
    fallback_request_id: str = "",
) -> dict[str, Any]:
    """Consume an OpenAI-compatible SSE stream into a chat.completion response dict."""
    completion_id = ""
    model = ""
    created: int | None = None
    system_fingerprint: str | None = None
    usage: dict[str, Any] | None = None
    choices_state: dict[int, dict[str, Any]] = {}
    seen_chunk = False
    done = False

    def handle_event(data_lines: list[str]) -> bool:
        nonlocal completion_id, model, created, system_fingerprint, usage, seen_chunk, done
        payload = "\n".join(data_lines).strip()
        if not payload:
            return False
        if payload == "[DONE]":
            done = True
            return True
        try:
            chunk = json.loads(payload)
        except ValueError as error:
            raise SpicyApiError(
                f"chat stream sent a malformed JSON event ({error}); the request may already have been billed. "
                "Check the console logs before retrying.",
                status=response.status,
                request_id=fallback_request_id,
                maybe_accepted=True,
            ) from error
        if not isinstance(chunk, dict):
            raise SpicyApiError(
                "chat stream sent a malformed JSON event; the request may already have been billed. "
                "Check the console logs before retrying.",
                status=response.status,
                request_id=fallback_request_id,
                maybe_accepted=True,
            )

        # Mid-stream error object (or non-200 envelope embedded in SSE).
        if isinstance(chunk.get("error"), Mapping) or (
            isinstance(chunk.get("code"), int) and chunk["code"] != 200 and "choices" not in chunk
        ):
            err_obj = chunk.get("error")
            err_status = (
                err_obj.get("status")
                if isinstance(err_obj, Mapping) and isinstance(err_obj.get("status"), int)
                else response.status
            )
            raise _chat_error_from_body(
                chunk,
                status=err_status,
                fallback_request_id=fallback_request_id,
                maybe_accepted=_extract_error_code(chunk) not in NON_RETRYABLE_CODES,
            )

        seen_chunk = True
        if isinstance(chunk.get("id"), str) and chunk["id"]:
            completion_id = chunk["id"]
        if isinstance(chunk.get("model"), str) and chunk["model"]:
            model = chunk["model"]
        if isinstance(chunk.get("created"), int) and not isinstance(chunk.get("created"), bool):
            created = chunk["created"]
        if isinstance(chunk.get("system_fingerprint"), str) and chunk["system_fingerprint"]:
            system_fingerprint = chunk["system_fingerprint"]
        if isinstance(chunk.get("usage"), Mapping) and chunk["usage"]:
            usage = dict(chunk["usage"])

        for raw_choice in chunk.get("choices") or []:
            if not isinstance(raw_choice, Mapping):
                continue
            raw_index = raw_choice.get("index", 0)
            idx = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else 0
            state = choices_state.setdefault(
                idx,
                {"role": "assistant", "content_parts": [], "reasoning_parts": [], "finish_reason": None},
            )
            delta = raw_choice.get("delta")
            if not isinstance(delta, Mapping):
                delta = raw_choice.get("message")
            if isinstance(delta, Mapping):
                if isinstance(delta.get("role"), str) and delta["role"]:
                    state["role"] = delta["role"]
                content = delta.get("content")
                if isinstance(content, str):
                    state["content_parts"].append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                            state["content_parts"].append(part["text"])
                reasoning = delta.get("reasoning_content")
                if isinstance(reasoning, str):
                    state["reasoning_parts"].append(reasoning)
            finish_reason = raw_choice.get("finish_reason")
            if finish_reason not in (None, ""):
                state["finish_reason"] = finish_reason
        return False

    buffer = bytearray()
    data_lines: list[str] = []
    total_bytes = 0

    def process_line(raw_line: bytes) -> bool:
        line = raw_line.rstrip(b"\r\n").decode("utf-8", errors="replace")
        if not line:
            if data_lines:
                finished = handle_event(data_lines)
                data_lines.clear()
                return finished
            return False
        if line.startswith(":"):
            # SSE keep-alive or comment line.
            return False
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            # Handle proxies that strip blank event delimiters between JSON data lines.
            if data_lines and _sse_data_is_complete(data_lines):
                finished = handle_event(data_lines)
                data_lines.clear()
                if finished:
                    return True
            data_lines.append(value)
        return False

    async for raw_chunk in response.content.iter_any():
        if interrupt_check is not None:
            interrupt_check()
        total_bytes += len(raw_chunk)
        if total_bytes > MAX_JSON_BYTES:
            raise SpicyApiError(
                f"chat stream exceeded the local limit of {MAX_JSON_BYTES} bytes",
                status=response.status,
                request_id=fallback_request_id,
                maybe_accepted=True,
            )
        buffer.extend(raw_chunk)
        while True:
            newline = buffer.find(b"\n")
            if newline == -1:
                break
            raw_line = bytes(buffer[: newline + 1])
            del buffer[: newline + 1]
            if process_line(raw_line):
                break
        if done:
            break

    if done and not response.content.at_eof():
        # Consume the trailing chunked EOF terminator when immediately available so aiohttp can
        # return the socket to the keep-alive pool instead of closing it.
        with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError):
            await asyncio.wait_for(response.content.read(1024), timeout=0.5)

    if not done and buffer:
        process_line(bytes(buffer))
        buffer.clear()
    if not done and data_lines:
        handle_event(data_lines)
        data_lines.clear()

    if not seen_chunk and not done:
        raise SpicyApiError(
            "chat stream ended without any completion chunks; the request may already have been billed. "
            "Check the console logs before retrying.",
            status=response.status,
            request_id=fallback_request_id,
            maybe_accepted=True,
        )
    if not choices_state:
        raise SpicyApiError(
            "chat stream ended without any completion choices; the request may already have been billed. "
            "Check the console logs before retrying.",
            status=response.status,
            request_id=fallback_request_id,
            maybe_accepted=True,
        )
    if not done and any(state["finish_reason"] in (None, "") for state in choices_state.values()):
        raise SpicyApiError(
            "chat stream ended before completion; the request may already have been billed. "
            "Check the console logs before retrying.",
            status=response.status,
            request_id=fallback_request_id,
            maybe_accepted=True,
        )

    choices_out: list[dict[str, Any]] = []
    for idx in sorted(choices_state):
        state = choices_state[idx]
        message: dict[str, Any] = {
            "role": state["role"],
            "content": "".join(state["content_parts"]),
        }
        if state["reasoning_parts"]:
            message["reasoning_content"] = "".join(state["reasoning_parts"])
        choices_out.append(
            {
                "index": idx,
                "message": message,
                "finish_reason": state["finish_reason"],
            }
        )

    result: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "choices": choices_out,
    }
    if model:
        result["model"] = model
    if created is not None:
        result["created"] = created
    if system_fingerprint is not None:
        result["system_fingerprint"] = system_fingerprint
    if usage is not None:
        result["usage"] = usage
    return result


async def interruptible_sleep(seconds: float, check: InterruptCheck | None) -> None:
    """Sleep in short slices so a cancel in ComfyUI takes effect within half a second."""
    remaining = max(0.0, seconds)
    while remaining > 0:
        if check is not None:
            check()
        step = min(0.5, remaining)
        await asyncio.sleep(step)
        remaining -= step
    if check is not None:
        check()


class _FileUploadStream:
    """Re-iterable async file stream so any dead-connection PUT retry reopens from byte 0."""

    def __init__(self, client: SpicyClient, file_path: str, expected_size: int) -> None:
        self._client = client
        self._file_path = file_path
        self._expected_size = expected_size
        self.opens = 0
        self._iterators: list[AsyncIterator[bytes]] = []

    def __aiter__(self) -> AsyncIterator[bytes]:
        self.opens += 1
        iterator = self._client._stream_file_chunks(self._file_path, self._expected_size)
        self._iterators.append(iterator)
        return iterator

    async def aclose(self) -> None:
        iterators = self._iterators
        self._iterators = []
        for iterator in iterators:
            aclose = getattr(iterator, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()


class SpicyClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        *,
        interrupt_check: InterruptCheck | None = None,
        session: aiohttp.ClientSession | None = None,
        shared_session: bool = True,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.interrupt_check = interrupt_check
        # Idempotency keys that were sent and not refused. Something may exist under each of them,
        # which is what a cancelled run has to know: cancelling interrupts a request anywhere.
        self.open_keys: set[str] = set()
        self._custom_session = session
        self._use_shared_session = session is None and shared_session
        self._owned_session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> SpicyClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close only a dedicated session owned by this client; never close shared or external sessions."""
        if self._owned_session is not None and not self._owned_session.closed:
            await self._owned_session.close()
        self._owned_session = None

    def _session_or_new(self) -> aiohttp.ClientSession:
        if self._custom_session is not None:
            return self._custom_session
        if self._use_shared_session:
            return get_shared_session()
        if self._owned_session is None or self._owned_session.closed:
            self._owned_session = _new_session()
        return self._owned_session

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}

    # -- Envelope requests ------------------------------------------------

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        retryable: bool = True,
        authenticated: bool = True,
    ) -> Any:
        """Call an endpoint that answers with the ``{code, msg, data, request_id}`` envelope.

        An error says with ``maybe_accepted`` whether any of the attempts may have been carried out.
        One unclear attempt is enough: a refusal that follows it says nothing about the earlier one.
        """
        session = self._session_or_new()
        request_headers = dict(self._auth_headers() if authenticated else {"Accept": "application/json"})
        request_headers.update(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body, separators=(",", ":")).encode()
            request_headers["Content-Type"] = "application/json"

        unclear = False
        created: dict[str, str] = {}
        idempotency_key = request_headers.get("Idempotency-Key", "")
        for attempt in range(MAX_RETRIES + 1):
            if self.interrupt_check is not None:
                self.interrupt_check()
            if idempotency_key:
                self.open_keys.add(idempotency_key)
            try:
                async with session.request(
                    method,
                    f"{self.base_url}{path}",
                    data=payload,
                    headers=request_headers,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as response:
                    status = response.status
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    created = _created_ids(status, response.headers) or created
                    raw = await _read_capped(response, MAX_JSON_BYTES)
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                # Without a connection nothing was sent.
                unclear = unclear or not isinstance(error, aiohttp.ClientConnectorError)
                if not unclear:
                    self.open_keys.discard(idempotency_key)
                if retryable and attempt < MAX_RETRIES:
                    await interruptible_sleep(_retry_delay(attempt, None), self.interrupt_check)
                    continue
                raise SpicyApiError(
                    f"network request to SpicyAPI failed: {error!r}",
                    maybe_accepted=unclear,
                    idempotency_key=idempotency_key,
                    **created,
                ) from error

            try:
                envelope = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as error:
                unclear = True
                if retryable and attempt < MAX_RETRIES and status in RETRYABLE_HTTP:
                    await interruptible_sleep(_retry_delay(attempt, retry_after), self.interrupt_check)
                    continue
                raise SpicyApiError(
                    f"SpicyAPI answered HTTP {status} with a body that is not JSON; a proxy or "
                    "firewall between ComfyUI and api.spicyapi.ai may be intercepting the request",
                    status=status,
                    retry_after=retry_after,
                    maybe_accepted=True,
                    idempotency_key=idempotency_key,
                    **created,
                ) from error

            envelope = envelope if isinstance(envelope, dict) else {}
            code = envelope.get("code")
            failed = not 200 <= status < 300 or code != 200
            unclear = unclear or (failed and not (_is_envelope(envelope) and _is_refusal(status, code, retry_after)))
            if failed and not unclear:
                self.open_keys.discard(idempotency_key)
            resend_helps = code not in NON_RETRYABLE_CODES and (status in RETRYABLE_HTTP or code in RETRYABLE_CODES)
            if failed and retryable and resend_helps and attempt < MAX_RETRIES:
                await interruptible_sleep(_retry_delay(attempt, retry_after), self.interrupt_check)
                continue
            if failed:
                message = envelope.get("msg")
                raise SpicyApiError(
                    message if isinstance(message, str) and message else f"request failed with HTTP {status}",
                    status=status,
                    code=code if isinstance(code, int) else None,
                    request_id=str(envelope.get("request_id") or ""),
                    retry_after=retry_after,
                    maybe_accepted=unclear,
                    reason=_reason(envelope.get("data")),
                    idempotency_key=idempotency_key,
                    **created,
                )
            if "data" not in envelope:
                raise SpicyApiError(
                    "successful response omitted data",
                    status=status,
                    maybe_accepted=True,
                    idempotency_key=idempotency_key,
                    **created,
                )
            return envelope["data"]
        raise AssertionError("retry loop exited unexpectedly")

    # -- Catalogue and account --------------------------------------------

    async def list_models(self) -> list[dict[str, Any]]:
        data = await self.request("GET", "/api/v1/models?includeSchema=1", timeout=20)
        items = data.get("items") if isinstance(data, dict) else None
        return [item for item in items or [] if isinstance(item, dict)]

    async def public_catalog(self) -> list[dict[str, Any]]:
        """The anonymous evaluation catalogue; it carries the one-line model summaries."""
        data = await self.request("GET", "/console/v1/catalog/models?locale=en", timeout=20, authenticated=False)
        items = data.get("items") if isinstance(data, dict) else None
        return [item for item in items or [] if isinstance(item, dict)]

    async def balance(self) -> dict[str, Any]:
        return await self.request("GET", "/api/v1/chat/credit")

    # -- Tasks ------------------------------------------------------------

    async def quote(self, model: str, input_data: Mapping[str, Any]) -> dict[str, Any]:
        return await self.request("POST", "/api/v1/jobs/quote", body={"model": model, "input": dict(input_data)})

    async def create_task(
        self,
        model: str,
        input_data: Mapping[str, Any],
        *,
        idempotency_key: str,
        quote_id: str | None = None,
        expected_cost: str | None = None,
    ) -> dict[str, Any]:
        """Submit one task. Every resend of this submission must reuse the same key."""
        body: dict[str, Any] = {"model": model, "input": dict(input_data)}
        if quote_id:
            body["quoteId"] = quote_id
        if expected_cost:
            body["expectedCost"] = expected_cost
        return await self.request(
            "POST",
            "/api/v1/jobs/createTask",
            body=body,
            headers={"Idempotency-Key": idempotency_key},
        )

    async def get_task(self, task_id: str) -> dict[str, Any]:
        query = urllib.parse.urlencode({"taskId": task_id})
        return _record(await self.request("GET", f"/api/v1/jobs/recordInfo?{query}"))

    async def wait_for_task(
        self,
        task_id: str,
        *,
        timeout_seconds: float,
        on_poll: Callable[[dict[str, Any], float], Awaitable[None] | None] | None = None,
    ) -> dict[str, Any]:
        """Poll until the task is terminal and every output file has a URL."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        interval = 2.0
        while True:
            elapsed = loop.time() - started
            if elapsed > timeout_seconds:
                raise SpicyApiError(
                    f"task {task_id} did not finish within {int(timeout_seconds)} seconds; it may "
                    "still be running on SpicyAPI. Check it in the console under Logs."
                )
            retry_after: float | None = None
            try:
                task = await self.get_task(task_id)
            except SpicyApiError as error:
                # One failed poll is not a failed task: keep polling while the budget lasts.
                if error.status and error.status < 500 and error.status not in (408, 429):
                    raise
                retry_after = error.retry_after
                task = None
            if task is not None:
                if on_poll is not None:
                    result = on_poll(task, elapsed)
                    if asyncio.iscoroutine(result):
                        await result
                state = task.get("state")
                if state in TERMINAL_STATES and not _has_pending_assets(task):
                    return task
                if state not in TERMINAL_STATES and state not in ACTIVE_STATES:
                    raise SpicyApiError(f"unknown task state {state!r} for task {task_id}")
            await interruptible_sleep(_poll_delay(interval, retry_after), self.interrupt_check)
            interval = min(interval * 1.5, 10.0)

    # -- Managed workflows ------------------------------------------------

    async def list_workflows(self) -> list[dict[str, Any]]:
        """List official managed preset pipelines."""
        data = await self.request("GET", "/api/v1/workflows", timeout=20)
        items = data.get("items") if isinstance(data, dict) else None
        return [item for item in items or [] if isinstance(item, dict)]

    async def run_workflow(
        self,
        preset: str,
        input_data: Mapping[str, Any],
        *,
        idempotency_key: str,
        retention_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Start a managed preset workflow. Resends must reuse the same Idempotency-Key."""
        headers = {"Idempotency-Key": idempotency_key}
        if retention_seconds is not None and retention_seconds > 0:
            headers["X-Spicy-Retention"] = str(int(retention_seconds))
        return await self.request(
            "POST",
            "/api/v1/workflows/run",
            body={"preset": preset, "input": dict(input_data)},
            headers=headers,
        )

    async def get_workflow(self, workflow_id: str) -> dict[str, Any]:
        """Fetch workflow progress and advance ready multi-step stages on the server."""
        encoded = urllib.parse.quote(workflow_id, safe="")
        return _record(await self.request("GET", f"/api/v1/workflows/{encoded}"))

    async def wait_for_workflow(
        self,
        workflow_id: str,
        *,
        timeout_seconds: float,
        on_poll: Callable[[dict[str, Any], float], Awaitable[None] | None] | None = None,
    ) -> dict[str, Any]:
        """Poll a managed workflow until it reaches a terminal state with deliverable output."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        interval = 2.0
        while True:
            elapsed = loop.time() - started
            if elapsed > timeout_seconds:
                raise SpicyApiError(
                    f"workflow {workflow_id} did not finish within {int(timeout_seconds)} seconds; it may "
                    "still be running on SpicyAPI. Check it in the console under Logs."
                )
            retry_after: float | None = None
            try:
                workflow = await self.get_workflow(workflow_id)
            except SpicyApiError as error:
                if error.status and error.status < 500 and error.status not in (408, 429):
                    raise
                retry_after = error.retry_after
                workflow = None
            if workflow is not None:
                if on_poll is not None:
                    result = on_poll(workflow, elapsed)
                    if asyncio.iscoroutine(result):
                        await result
                state = workflow.get("state")
                if state in TERMINAL_STATES and not _has_pending_assets(workflow):
                    return workflow
                if state not in TERMINAL_STATES and state not in ACTIVE_STATES:
                    raise SpicyApiError(f"unknown workflow state {state!r} for workflow {workflow_id}")
            await interruptible_sleep(_poll_delay(interval, retry_after), self.interrupt_check)
            interval = min(interval * 1.5, 10.0)

    # -- Files ------------------------------------------------------------

    async def download_url(
        self,
        task_id: str,
        *,
        key: str | None = None,
        download: bool = False,
    ) -> dict[str, Any]:
        """Create a short-lived signed download URL for an output asset of a task."""
        clean_task_id = str(task_id or "").strip()
        if not clean_task_id:
            raise ValueError("task_id is required")
        body: dict[str, Any] = {"taskId": clean_task_id}
        if key:
            body["key"] = str(key)
        if download:
            body["download"] = True
        data = await self.request("POST", "/api/v1/common/download-url", body=body)
        if not isinstance(data, dict) or not isinstance(data.get("url"), str) or not data["url"]:
            raise SpicyApiError("download-url response omitted url")
        return data

    async def _request_upload_ticket(self, size: int, content_type: str) -> dict[str, Any]:
        # The ticket is never retried: each one is a signed write authorisation against a tight
        # per-account fuse, and a second ticket does not make the first one usable.
        ticket = await self.request(
            "POST",
            "/api/v1/common/upload-url",
            body={"contentType": content_type, "bytes": size},
            retryable=False,
        )
        max_bytes = ticket.get("maxBytes")
        if isinstance(max_bytes, int) and size > max_bytes:
            raise SpicyApiError(f"the file is {size} bytes but this upload accepts at most {max_bytes}")
        return ticket

    async def _put_and_commit(
        self,
        ticket: Mapping[str, Any],
        payload: Any,
        put_headers: dict[str, str],
        *,
        payload_factory: Callable[[], Any] | None = None,
        retry_dead_connection: bool = False,
    ) -> str:
        session = self._session_or_new()
        max_attempts = 2 if retry_dead_connection else 1
        status = 0
        total_opens = 0
        for attempt in range(max_attempts):
            if self.interrupt_check is not None:
                self.interrupt_check()
            body = payload_factory() if payload_factory is not None else payload
            got_response = False
            try:
                async with session.request(
                    str(ticket.get("method") or "PUT"),
                    str(ticket["uploadUrl"]),
                    data=body,
                    headers=put_headers,
                    skip_auto_headers=("Content-Type",),
                    timeout=aiohttp.ClientTimeout(total=UPLOAD_TIMEOUT_SECONDS),
                ) as response:
                    got_response = True
                    status = response.status
                    await response.read()
                break
            except asyncio.TimeoutError as error:
                raise SpicyApiError(f"uploading the file failed: {error!r}") from error
            except aiohttp.ClientError as error:
                total_opens += max(1, int(getattr(body, "opens", 1)))
                if not got_response and total_opens < max_attempts and attempt + 1 < max_attempts:
                    continue
                raise SpicyApiError(f"uploading the file failed: {error!r}") from error
            finally:
                aclose = getattr(body, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()
        if not 200 <= status < 300:
            refused = STORAGE_REFUSED if 400 <= status < 500 else ""
            raise SpicyApiError(f"uploading the file failed with HTTP {status}{refused}", status=status)
        file_id = urllib.parse.quote(str(ticket["fileId"]), safe="")
        committed = await self.request("POST", f"/api/v1/files/{file_id}/commit")
        uri = committed.get("uri") if isinstance(committed, dict) else None
        if not isinstance(uri, str) or not uri:
            raise SpicyApiError("the upload was committed but no file URI came back")
        return uri

    async def _stream_file_chunks(self, file_path: str, expected_size: int) -> AsyncIterator[bytes]:
        handle = await asyncio.to_thread(open, file_path, "rb")
        sent = 0
        try:
            while sent < expected_size:
                if self.interrupt_check is not None:
                    self.interrupt_check()
                to_read = min(UPLOAD_CHUNK_BYTES, expected_size - sent)
                chunk = await asyncio.to_thread(handle.read, to_read)
                if not chunk:
                    raise SpicyApiError(f"file changed size while uploading ({sent} of {expected_size} bytes read)")
                sent += len(chunk)
                yield chunk
        finally:
            await asyncio.to_thread(handle.close)

    async def upload(self, data: bytes, content_type: str) -> str:
        """Ticket, PUT and commit. Returns the ``spicy://`` URI that goes into task input."""
        ticket = await self._request_upload_ticket(len(data), content_type)
        # Every ticket header goes out exactly as received: Content-Type and Content-Length are
        # both part of the signature. No Authorization header, the URL is its own credential.
        put_headers = {str(k): str(v) for k, v in (ticket.get("headers") or {}).items()}
        return await self._put_and_commit(ticket, data, put_headers, retry_dead_connection=True)

    async def upload_file(self, path: str | os.PathLike[str], content_type: str) -> str:
        """Stream a local file to object storage in chunks without loading it all into memory."""
        file_path = os.fspath(path)
        size = await asyncio.to_thread(os.path.getsize, file_path)
        ticket = await self._request_upload_ticket(size, content_type)
        put_headers = {str(k): str(v) for k, v in (ticket.get("headers") or {}).items()}
        # Signed object-storage PUTs require an exact Content-Length instead of chunked encoding.
        if not any(k.lower() == "content-length" for k in put_headers):
            put_headers["Content-Length"] = str(size)
        payload_factory: Callable[[], Any] = (
            (lambda: b"") if size == 0 else (lambda: _FileUploadStream(self, file_path, size))
        )
        return await self._put_and_commit(
            ticket,
            b"",
            put_headers,
            payload_factory=payload_factory,
            retry_dead_connection=True,
        )

    async def download(self, url: str, *, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
        """Fetch an output file into memory. The signed URL is the credential; no API key is attached."""
        session = self._session_or_new()
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            if self.interrupt_check is not None:
                self.interrupt_check()
            retry_after: float | None = None
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=DOWNLOAD_TIMEOUT_SECONDS)) as response:
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    if response.status in RETRYABLE_HTTP and attempt < MAX_RETRIES:
                        last_error = SpicyApiError(
                            f"HTTP {response.status}", status=response.status, retry_after=retry_after
                        )
                    elif not 200 <= response.status < 300:
                        raise SpicyApiError(
                            f"downloading the result failed with HTTP {response.status}"
                            + (STORAGE_REFUSED if response.status < 500 else ""),
                            status=response.status,
                            retry_after=retry_after,
                        )
                    else:
                        return await _read_capped(response, max_bytes)
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                last_error = error
            if attempt < MAX_RETRIES:
                await interruptible_sleep(_retry_delay(attempt, retry_after), self.interrupt_check)
        raise SpicyApiError(f"downloading the result failed: {last_error!r}")

    async def download_to_file(
        self,
        url: str,
        dest_path: str | os.PathLike[str] | None = None,
        *,
        directory: str | os.PathLike[str] | None = None,
        suffix: str = "",
        max_bytes: int = MAX_DOWNLOAD_BYTES,
    ) -> Path:
        """Stream an output file directly to disk in chunks while enforcing ``max_bytes``."""
        session = self._session_or_new()
        target = Path(dest_path) if dest_path is not None else None
        target_dir = target.parent if target is not None else (Path(directory) if directory is not None else None)
        if target_dir is not None:
            await asyncio.to_thread(target_dir.mkdir, parents=True, exist_ok=True)
        temp_suffix = suffix or (target.suffix if target is not None else "")

        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            if self.interrupt_check is not None:
                self.interrupt_check()
            retry_after: float | None = None
            temp_path: str | None = None
            handle: Any = None
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=DOWNLOAD_TIMEOUT_SECONDS)) as response:
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    if response.status in RETRYABLE_HTTP and attempt < MAX_RETRIES:
                        last_error = SpicyApiError(
                            f"HTTP {response.status}", status=response.status, retry_after=retry_after
                        )
                    elif not 200 <= response.status < 300:
                        raise SpicyApiError(
                            f"downloading the result failed with HTTP {response.status}"
                            + (STORAGE_REFUSED if response.status < 500 else ""),
                            status=response.status,
                            retry_after=retry_after,
                        )
                    else:
                        if response.content_length is not None and response.content_length > max_bytes:
                            raise SpicyApiError(f"response body exceeded the local limit of {max_bytes} bytes")
                        fd, temp_path = await asyncio.to_thread(
                            tempfile.mkstemp,
                            prefix=".spicyapi-dl-" if target is not None else "spicyapi-dl-",
                            suffix=temp_suffix,
                            dir=str(target_dir) if target_dir is not None else None,
                        )
                        handle = os.fdopen(fd, "wb")
                        total = 0
                        async for chunk in response.content.iter_chunked(DOWNLOAD_CHUNK_BYTES):
                            if self.interrupt_check is not None:
                                self.interrupt_check()
                            total += len(chunk)
                            if total > max_bytes:
                                raise SpicyApiError(f"response body exceeded the local limit of {max_bytes} bytes")
                            await asyncio.to_thread(handle.write, chunk)
                        await asyncio.to_thread(handle.close)
                        handle = None
                        if target is not None:
                            await asyncio.to_thread(os.replace, temp_path, target)
                            temp_path = None
                            return target
                        final_path = Path(temp_path)
                        temp_path = None
                        return final_path
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                last_error = error
                if handle is not None:
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(handle.close)
                if temp_path is not None:
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(os.unlink, temp_path)
            except BaseException:
                if handle is not None:
                    with contextlib.suppress(OSError):
                        handle.close()
                if temp_path is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(temp_path)
                raise
            if attempt < MAX_RETRIES:
                await interruptible_sleep(_retry_delay(attempt, retry_after), self.interrupt_check)
        raise SpicyApiError(f"downloading the result failed: {last_error!r}")

    # -- Chat (OpenAI-compatible surface) ---------------------------------

    async def chat_completion(self, body: Mapping[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        """POST /v1/chat/completions, streaming SSE internally by default to avoid idle timeouts."""
        session = self._session_or_new()
        req_body: dict[str, Any] = dict(body)
        if "stream" not in req_body:
            req_body["stream"] = True
        if req_body.get("stream"):
            raw_opts = req_body.get("stream_options")
            stream_options = dict(raw_opts) if isinstance(raw_opts, Mapping) else {}
            stream_options.setdefault("include_usage", True)
            req_body["stream_options"] = stream_options
        headers = {
            **self._auth_headers(),
            "Accept": "text/event-stream, application/json",
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key,
        }
        payload = json.dumps(req_body, separators=(",", ":")).encode()
        unclear = False
        created: dict[str, str] = {}
        for attempt in range(MAX_RETRIES + 1):
            if self.interrupt_check is not None:
                self.interrupt_check()
            self.open_keys.add(idempotency_key)
            stream_started = False
            stream_status = 0
            stream_request_id = ""
            try:
                async with session.post(
                    f"{self.base_url}/v1/chat/completions",
                    data=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=600),
                ) as response:
                    status = response.status
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    header_request_id = str(response.headers.get("X-Request-Id") or "")
                    content_type = (response.headers.get("Content-Type") or "").lower()
                    created = _created_ids(status, response.headers) or created

                    if 200 <= status < 300 and "text/event-stream" in content_type:
                        stream_started = True
                        stream_status = status
                        stream_request_id = header_request_id
                        try:
                            return await _read_chat_sse(
                                response,
                                interrupt_check=self.interrupt_check,
                                fallback_request_id=header_request_id,
                            )
                        except SpicyApiError as error:
                            error.task_id = created.get("task_id", "")
                            raise

                    raw = await _read_capped(response, MAX_JSON_BYTES)
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                if stream_started:
                    raise SpicyApiError(
                        f"chat stream disconnected before completion ({error!r}); "
                        "the request may already have been billed. Check the console logs before retrying.",
                        status=stream_status,
                        request_id=stream_request_id,
                        maybe_accepted=True,
                        **created,
                    ) from error
                unclear = unclear or not isinstance(error, aiohttp.ClientConnectorError)
                if not unclear:
                    self.open_keys.discard(idempotency_key)
                if attempt < MAX_RETRIES:
                    await interruptible_sleep(_retry_delay(attempt, None), self.interrupt_check)
                    continue
                raise SpicyApiError(
                    f"network request to SpicyAPI failed: {error!r}",
                    maybe_accepted=unclear,
                    idempotency_key=idempotency_key,
                    **created,
                ) from error

            try:
                parsed = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                parsed = {}
            parsed_dict = parsed if isinstance(parsed, dict) else {}

            if 200 <= status < 300 and parsed_dict:
                # Non-streaming calls kept alive past ~30s can deliver a late error object in a 200 body.
                if isinstance(parsed_dict.get("error"), Mapping):
                    err = _chat_error_from_body(
                        parsed_dict,
                        status=status,
                        fallback_request_id=header_request_id,
                        retry_after=retry_after,
                        maybe_accepted=unclear
                        or not _is_refusal(status, _extract_error_code(parsed_dict), retry_after),
                    )
                    err.task_id = created.get("task_id", "")
                    if err.code not in NON_RETRYABLE_CODES and err.code in RETRYABLE_CODES and attempt < MAX_RETRIES:
                        await interruptible_sleep(_retry_delay(attempt, retry_after), self.interrupt_check)
                        continue
                    raise err
                return parsed_dict

            code = _extract_error_code(parsed_dict)
            # Only SpicyAPI's own refusal proves that the request was not carried out.
            unclear = unclear or not (_is_compat_error(parsed_dict) and _is_refusal(status, code, retry_after))
            if not unclear:
                self.open_keys.discard(idempotency_key)
            resend_helps = code not in NON_RETRYABLE_CODES and (status in RETRYABLE_HTTP or code in RETRYABLE_CODES)
            if resend_helps and attempt < MAX_RETRIES:
                await interruptible_sleep(_retry_delay(attempt, retry_after), self.interrupt_check)
                continue
            err = _chat_error_from_body(
                parsed_dict,
                status=status,
                fallback_request_id=header_request_id,
                retry_after=retry_after,
                maybe_accepted=unclear,
            )
            err.task_id = created.get("task_id", "")
            raise err
        raise AssertionError("retry loop exited unexpectedly")


def _record(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        # Without a status: waiting goes on, as after any other poll that brought nothing.
        raise SpicyApiError("SpicyAPI answered without a record")
    return data


def output_removed(task: Mapping[str, Any]) -> bool:
    """Whether the stored output is gone: it expired, or the account deleted it."""
    return task.get("contentState") in ("expired", "purged")


def _has_pending_assets(task: Mapping[str, Any]) -> bool:
    """A succeeded task can still have output files that have not landed yet."""
    if task.get("state") != "succeeded":
        return False
    return any(
        isinstance(asset, Mapping) and asset.get("pending") and not asset.get("unavailable")
        for asset in output_assets(task)
    )


def output_assets(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    output = task.get("output")
    if not isinstance(output, Mapping):
        return []
    assets = output.get("assets")
    if not isinstance(assets, list):
        return []
    return [dict(asset) for asset in assets if isinstance(asset, Mapping)]


def output_text(task: Mapping[str, Any]) -> str | None:
    output = task.get("output")
    if not isinstance(output, Mapping):
        return None
    text = output.get("text")
    return text if isinstance(text, str) else None
