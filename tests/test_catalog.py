"""Tests for catalogue TTL caching and parallel live catalogue fetching."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from spicyapi_nodes import catalog, config

try:
    import aiohttp  # noqa: F401
except ImportError:  # pragma: no cover
    aiohttp = None


SAMPLE_MODEL = {
    "model": "acme/demo/text-to-image",
    "displayName": "Demo Image",
    "modality": "image",
    "tasks": ["text-to-image"],
    "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}},
}


class CatalogCacheAndParallelFetchTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        patcher = mock.patch.dict(
            os.environ,
            {
                config.ENV_CONFIG_DIR: self.home.name,
                config.ENV_API_KEY: "sk-test-catalog",
            },
            clear=False,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.home.cleanup)
        os.environ.pop(catalog.ENV_CATALOG_TTL, None)

    def _write_disk_cache(self, fetched_at: int, items: list[dict]) -> Path:
        path = Path(self.home.name) / "catalog-cache.json"
        path.write_text(json.dumps({"fetchedAt": fetched_at, "items": items}), encoding="utf-8")
        return path

    async def test_fresh_disk_cache_returns_without_calling_live_api(self):
        now = int(time.time())
        self._write_disk_cache(now - 60, [SAMPLE_MODEL])

        with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock()) as live_mock:
            items, source, fetched_at = await catalog.load()

        live_mock.assert_not_called()
        self.assertEqual(source, "cache")
        self.assertEqual(fetched_at, now - 60)
        self.assertEqual(items, [SAMPLE_MODEL])

    async def test_expired_disk_cache_refreshes_live_and_rewrites_cache(self):
        stale_ts = int(time.time()) - catalog.DEFAULT_CACHE_TTL_SECONDS - 10
        self._write_disk_cache(stale_ts, [SAMPLE_MODEL])
        refreshed = [{**SAMPLE_MODEL, "displayName": "Updated Demo"}]

        with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(return_value=refreshed)) as live_mock:
            items, source, fetched_at = await catalog.load()

        live_mock.assert_awaited_once_with("sk-test-catalog")
        self.assertEqual(source, "live")
        self.assertEqual(items, refreshed)
        self.assertIsNotNone(fetched_at)
        saved = json.loads((Path(self.home.name) / "catalog-cache.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["items"], refreshed)

    async def test_zero_ttl_env_forces_live_refresh(self):
        self._write_disk_cache(int(time.time()), [SAMPLE_MODEL])
        refreshed = [{**SAMPLE_MODEL, "displayName": "Fresh Live"}]

        with (
            mock.patch.dict(os.environ, {catalog.ENV_CATALOG_TTL: "0"}),
            mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(return_value=refreshed)) as live_mock,
        ):
            items, source, _ = await catalog.load()

        live_mock.assert_awaited_once()
        self.assertEqual(source, "live")
        self.assertEqual(items, refreshed)

    async def test_live_failure_falls_back_to_stale_disk_cache(self):
        stale_ts = int(time.time()) - catalog.DEFAULT_CACHE_TTL_SECONDS - 100
        self._write_disk_cache(stale_ts, [SAMPLE_MODEL])

        with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(side_effect=RuntimeError("offline"))):
            items, source, fetched_at = await catalog.load()

        self.assertEqual(source, "cache")
        self.assertEqual(fetched_at, stale_ts)
        self.assertEqual(items, [SAMPLE_MODEL])

    @unittest.skipIf(aiohttp is None, "aiohttp is not installed")
    async def test_fetch_live_runs_both_catalogue_requests_in_parallel(self):
        from spicyapi_nodes import client as client_mod

        models_entered = asyncio.Event()
        public_entered = asyncio.Event()

        class ParallelFakeClient:
            def __init__(self, api_key, base_url):
                self.api_key = api_key
                self.base_url = base_url

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def list_models(self):
                models_entered.set()
                # Would time out if public_catalog() did not run concurrently.
                await asyncio.wait_for(public_entered.wait(), timeout=2.0)
                return [SAMPLE_MODEL]

            async def public_catalog(self):
                public_entered.set()
                await asyncio.wait_for(models_entered.wait(), timeout=2.0)
                return [{"model": SAMPLE_MODEL["model"], "summary": "Fast demo", "familyPageSlug": "demo"}]

        with mock.patch.object(client_mod, "SpicyClient", ParallelFakeClient):
            items = await catalog.fetch_live("sk-test-catalog")

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["summary"], "Fast demo")
        self.assertEqual(items[0]["familyPageSlug"], "demo")

    @unittest.skipIf(aiohttp is None, "aiohttp is not installed")
    async def test_fetch_live_tolerates_public_catalog_failure(self):
        from spicyapi_nodes import client as client_mod

        class PublicFailingClient:
            def __init__(self, api_key, base_url):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def list_models(self):
                return [SAMPLE_MODEL]

            async def public_catalog(self):
                raise RuntimeError("public endpoint down")

        with mock.patch.object(client_mod, "SpicyClient", PublicFailingClient):
            items = await catalog.fetch_live("sk-test-catalog")

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["model"], SAMPLE_MODEL["model"])


if __name__ == "__main__":
    unittest.main()
