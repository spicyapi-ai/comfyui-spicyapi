"""Paid runs whose result has not reached the user yet, remembered while ComfyUI is running.

A run is paid for when its task is created, not when its picture shows up. Whatever goes wrong in
between (a lost answer, a cancelled wait, a failed download or decode), ComfyUI runs the node again
the next time the workflow is queued. Without a memory that is a second task and a second charge;
with it, the node goes back to the task it already has.

Nothing here talks to the network or to ComfyUI.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

log = logging.getLogger("spicyapi")

MAX_PENDING_RUNS = 256
# SpicyAPI keeps an Idempotency-Key for 24 hours. The margin covers clocks that disagree and the
# time a resend takes.
KEY_LIFETIME_SECONDS = 23 * 3600

# Query parameters that sign a link for a while without changing what it points at.
_SIGNATURE_PREFIXES = ("x-amz-", "x-goog-")


class UploadedFile(str):
    """A ``spicy://`` URI that knows which content it stands for."""

    content: str

    def __new__(cls, uri: str, content: str) -> UploadedFile:
        self = super().__new__(cls, uri)
        self.content = content
        return self


def _by_content(value: Any) -> Any:
    """The same input with every upload replaced by its content, and every link by its target.

    An upload gets a new URI each time it is sent and a signed link changes every time it is issued,
    so neither says whether two runs are the same.
    """
    if isinstance(value, UploadedFile):
        return {"content": value.content}
    if isinstance(value, str) and value.startswith(("http://", "https://")):
        parts = urllib.parse.urlsplit(value)
        query = [
            pair
            for pair in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
            if not pair[0].lower().startswith(_SIGNATURE_PREFIXES)
        ]
        return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
    if isinstance(value, Mapping):
        return {str(name): _by_content(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_by_content(item) for item in value]
    return value


def digest(*parts: Any) -> str:
    """A fingerprint of ``parts``, so that no prompt or key has to be kept to compare them."""
    return hashlib.sha256(json.dumps(_by_content(parts), sort_keys=True, default=str).encode()).hexdigest()


@dataclass(eq=False)
class PendingRun:
    """One paid run, from just before it is submitted until its result has been delivered."""

    kind: str  # "task" or "workflow"
    group: str
    identity: str
    node_id: str | None
    # Sent again exactly as it was: under one key, SpicyAPI accepts only one input.
    payload: dict[str, Any] = field(repr=False)
    key: str
    estimated: str = ""
    worst: Decimal | None = None
    created_id: str = ""
    # Something may exist under the key: an attempt ended without an answer that says otherwise.
    unclear: bool = False
    # Turned away for now (HTTP 429). Nothing exists, and the next attempt goes on under this key.
    throttled: bool = False
    # The task is known to have succeeded, so it is known to have been charged.
    succeeded: bool = False
    # Nothing is left to collect: it failed and was refunded, or its output is gone.
    over: bool = False
    claimed: bool = True
    started_wall: float = field(default_factory=time.time)
    started_monotonic: float = field(default_factory=time.monotonic)

    @property
    def age_seconds(self) -> float:
        # A monotonic clock may stop while the computer sleeps, and a wall clock can be set back.
        return max(time.time() - self.started_wall, time.monotonic() - self.started_monotonic)

    @property
    def key_expired(self) -> bool:
        return self.age_seconds > KEY_LIFETIME_SECONDS

    def describe(self) -> str:
        return f"{self.kind} {self.created_id}" if self.created_id else f"{self.kind} under key {self.key}"

    def restart(self, payload: dict[str, Any], estimated: str = "", worst: Decimal | None = None) -> None:
        """Submit under a new key. Only for a run that was refused, so that nothing is left behind."""
        self.payload, self.estimated, self.worst = payload, estimated, worst
        self.key = str(uuid.uuid4())
        self.started_wall, self.started_monotonic = time.time(), time.monotonic()


class RunMemory:
    """The undelivered runs of this process.

    Two nodes, or two queued prompts, can ask for the same thing at the same time, and each is owed
    its own result. So a run belongs to whoever is working on it: ``claim`` hands out every run at
    most once, and only ``release`` offers it again.
    """

    def __init__(self, limit: int = MAX_PENDING_RUNS) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._runs: list[PendingRun] = []  # oldest first

    def __len__(self) -> int:
        return len(self._runs)

    def has_unclaimed(self, group: str) -> bool:
        with self._lock:
            return any(run.group == group and not run.claimed for run in self._runs)

    def claim(self, identity: str, node_id: str | None) -> PendingRun | None:
        """An undelivered run of the same thing, this node's own first and the oldest first."""
        with self._lock:
            matches = [run for run in self._runs if run.identity == identity and not run.claimed]
            if not matches:
                return None
            run = next((run for run in matches if run.node_id == node_id), matches[0])
            run.claimed = True
            run.node_id = node_id
            return run

    def add(self, run: PendingRun) -> PendingRun:
        """Remember a run that is about to be submitted. It starts out claimed."""
        with self._lock:
            self._runs.append(run)
            excess = len(self._runs) - self._limit
            dropped = [old for old in self._runs if not old.claimed][: max(excess, 0)]
            self._runs = [old for old in self._runs if old not in dropped]
        for old in dropped:
            log.warning(
                "SpicyAPI: too many undelivered runs to remember; letting go of %s. Its result stays in the "
                "console logs, and running its node again is a new paid run.",
                old.describe(),
            )
        return run

    def release(self, run: PendingRun) -> None:
        with self._lock:
            run.claimed = False

    def forget(self, run: PendingRun) -> None:
        with self._lock:
            self._runs = [old for old in self._runs if old is not run]

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()
