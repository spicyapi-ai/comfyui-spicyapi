"""The model list that the nodes are generated from.

ComfyUI defines node types once, at startup, so the catalogue is resolved then, in this order:

1. a fresh on-disk cache within the TTL window (default one hour), avoiding redundant startup calls;
2. live from the API, when a key is configured (fetching the authenticated and public lists in
   parallel, then caching the result on disk);
3. a stale on-disk cache from the last successful live fetch;
4. the snapshot shipped with this package, so the nodes exist before a key is set.

The first start with a key has no cache to fall back on, only the snapshot, which is as old as this
release. It waits a few seconds for the live list; if that takes longer, the list is still saved in
the background for the next start.

A model added to SpicyAPI shows up on restart once the cache TTL elapses (or immediately after
re-saving the API key in Settings), with no update to this package.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger("spicyapi")

SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog-snapshot.json"
DEFAULT_CACHE_TTL_SECONDS = 3600
ENV_CATALOG_TTL = "SPICYAPI_CATALOG_TTL"
FIRST_START_WAIT_SECONDS = 5.0

# Keeps fetches that outlive the wait above from being garbage collected.
_background: set[asyncio.Task[Any]] = set()

# Only what the nodes use; the full catalogue entry carries much more.
KEPT_FIELDS = (
    "model",
    "displayName",
    "familyDisplayName",
    "provider",
    "modality",
    "tasks",
    "inputSchema",
    "pricing",
    "startingPrice",
    "taskTimeoutSeconds",
    "policyTier",
    "enabled",
    "summary",
    "familyPageSlug",
)


def slim(items: list[dict[str, Any]], public: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep what the nodes use, plus the summary and page slug from the public catalogue."""
    kept: list[dict[str, Any]] = []
    for item in items:
        model_id = item.get("model")
        if not isinstance(model_id, str) or not isinstance(item.get("inputSchema"), dict):
            continue
        entry = {key: item[key] for key in KEPT_FIELDS if key in item}
        for key in ("summary", "familyPageSlug"):
            value = (public.get(model_id) or {}).get(key) or item.get(key)
            if value:
                entry[key] = value
        kept.append(entry)
    # The API lists models newest first; that order is kept for menus and the chat model list.
    return kept


def _cache_path() -> Path:
    return config.config_dir() / "catalog-cache.json"


def cache_ttl_seconds() -> float:
    """Return the catalogue cache TTL in seconds (0 disables TTL reuse)."""
    raw = os.environ.get(ENV_CATALOG_TTL, "").strip()
    if not raw:
        return float(DEFAULT_CACHE_TTL_SECONDS)
    try:
        value = float(raw)
    except ValueError:
        return float(DEFAULT_CACHE_TTL_SECONDS)
    return max(0.0, value)


def cache_scope(base_url: str, api_key: str) -> str:
    """Return an opaque scope hash tying cached catalogue data to the base URL and API key."""
    return hashlib.sha256(f"{base_url.rstrip('/')}\n{api_key}".encode()).hexdigest()[:32]


def _is_cache_fresh(
    cached: dict[str, Any] | None,
    *,
    expected_scope: str | None = None,
    now: float | None = None,
    ttl_seconds: float | None = None,
) -> bool:
    if not cached or not cached.get("items"):
        return False
    if expected_scope is not None and cached.get("scope") != expected_scope:
        return False
    ttl = cache_ttl_seconds() if ttl_seconds is None else max(0.0, float(ttl_seconds))
    if ttl <= 0:
        return False
    fetched_at = cached.get("fetchedAt")
    if isinstance(fetched_at, bool) or not isinstance(fetched_at, (int, float)):
        return False
    current = time.time() if now is None else now
    age = current - float(fetched_at)
    # Reject timestamps far in the future so a corrupt clock cannot freeze the cache forever.
    return -60.0 <= age < ttl


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    return data


def write_cache(items: list[dict[str, Any]], *, scope: str | None = None) -> None:
    if scope is None:
        api_key, _ = config.get_api_key()
        scope = cache_scope(config.get_base_url(), api_key)
    directory = config.config_dir()
    directory.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".catalog-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"fetchedAt": int(time.time()), "scope": scope, "items": items}, handle)
        os.replace(temp_path, _cache_path())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_path)
        raise


def cached_public_fields() -> dict[str, dict[str, Any]]:
    """Summaries and page slugs from the snapshot and the cache, for when the public list fails."""
    known: dict[str, dict[str, Any]] = {}
    for source in (_read_json(SNAPSHOT_PATH), _read_json(_cache_path())):
        for item in (source or {}).get("items") or []:
            if isinstance(item, dict) and item.get("model"):
                fields = {k: item[k] for k in ("summary", "familyPageSlug") if item.get(k)}
                known.setdefault(item["model"], {}).update(fields)
    return known


async def fetch_live(api_key: str) -> list[dict[str, Any]]:
    """Fetch the authenticated catalogue (with schemas) and public one-line summaries in parallel."""
    from .client import SpicyClient

    async with SpicyClient(api_key, config.get_base_url()) as client:
        items_result, public_result = await asyncio.gather(
            client.list_models(),
            client.public_catalog(),
            return_exceptions=True,
        )
    if isinstance(items_result, BaseException):
        raise items_result
    public = cached_public_fields()
    if isinstance(public_result, BaseException):
        if not isinstance(public_result, Exception):
            raise public_result
        # Summaries and links are decoration; never fail the load on them.
        log.info("SpicyAPI: model summaries unavailable (%s)", public_result)
    else:
        for entry in public_result:
            if entry.get("model"):
                fields = {k: entry[k] for k in ("summary", "familyPageSlug") if entry.get(k)}
                public.setdefault(entry["model"], {}).update(fields)
    return slim(items_result, public)


async def _fetch_and_cache(api_key: str, scope: str | None) -> list[dict[str, Any]]:
    items = await fetch_live(api_key)
    if items:
        try:
            write_cache(items, scope=scope)
        except OSError as error:
            log.warning("SpicyAPI: could not write the catalogue cache: %s", error)
    return items


def _background_done(task: asyncio.Task[Any]) -> None:
    _background.discard(task)
    if not task.cancelled() and task.exception() is not None:
        log.warning("SpicyAPI: could not load the live model list in the background (%s)", task.exception())


async def _first_fetch(api_key: str, scope: str | None) -> list[dict[str, Any]]:
    """The live list if it arrives soon; otherwise nothing now, and a cache for the next start."""
    task = asyncio.ensure_future(_fetch_and_cache(api_key, scope))
    done, _ = await asyncio.wait({task}, timeout=FIRST_START_WAIT_SECONDS)
    if done:
        return task.result()
    _background.add(task)
    task.add_done_callback(_background_done)
    log.warning(
        "SpicyAPI: the live model list is slow to load; starting with the one shipped with this version. "
        "Restart ComfyUI later to pick up the live list."
    )
    return []


async def load(
    *,
    allow_live: bool = True,
    force_refresh: bool = False,
) -> tuple[list[dict[str, Any]], str, int | None]:
    """Return (items, source, fetchedAt). Source is live, cache, snapshot or empty."""
    cached = _read_json(_cache_path())
    api_key, _ = config.get_api_key()
    expected_scope = cache_scope(config.get_base_url(), api_key) if api_key else None
    if not force_refresh and _is_cache_fresh(cached, expected_scope=expected_scope):
        return cached["items"], "cache", cached.get("fetchedAt")

    if api_key and allow_live:
        try:
            fetch = _first_fetch if cached is None and not force_refresh else _fetch_and_cache
            items = await fetch(api_key, expected_scope)
            if items:
                return items, "live", int(time.time())
        except Exception as error:
            log.warning("SpicyAPI: could not load the live model list, using a saved copy (%s)", error)

    if cached and cached["items"]:
        return cached["items"], "cache", cached.get("fetchedAt")
    snapshot = _read_json(SNAPSHOT_PATH)
    if snapshot and snapshot["items"]:
        return snapshot["items"], "snapshot", snapshot.get("fetchedAt")
    return [], "empty", None
