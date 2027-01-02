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
        os.environ.pop(config.ENV_BASE_URL, None)

    def _write_disk_cache(
        self,
        fetched_at: int,
        items: list[dict],
        *,
        scope: str | None = None,
        include_scope: bool = True,
    ) -> Path:
        path = Path(self.home.name) / "catalog-cache.json"
        payload: dict = {"fetchedAt": fetched_at, "items": items}
        if include_scope:
            if scope is None:
                api_key, _ = config.get_api_key()
                scope = catalog.cache_scope(config.get_base_url(), api_key)
            payload["scope"] = scope
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    async def test_fresh_disk_cache_returns_without_calling_live_api(self):
        now = int(time.time())
        scope = catalog.cache_scope(config.get_base_url(), "sk-test-catalog")
        self._write_disk_cache(now - 60, [SAMPLE_MODEL], scope=scope)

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
        self.assertEqual(saved["scope"], catalog.cache_scope(config.get_base_url(), "sk-test-catalog"))

    async def test_switching_api_key_does_not_reuse_previous_account_cache(self):
        items_a = [{**SAMPLE_MODEL, "startingPrice": "0.010"}]
        items_b = [{**SAMPLE_MODEL, "startingPrice": "0.200"}]

        with mock.patch.dict(os.environ, {config.ENV_API_KEY: "sk-account-a"}):
            catalog.write_cache(items_a)
            with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock()) as live_a:
                loaded_a, source_a, _ = await catalog.load()
            live_a.assert_not_called()
            self.assertEqual(source_a, "cache")
            self.assertEqual(loaded_a[0]["startingPrice"], "0.010")

        with mock.patch.dict(os.environ, {config.ENV_API_KEY: "sk-account-b"}):
            with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(return_value=items_b)) as live_b:
                loaded_b, source_b, _ = await catalog.load()
            live_b.assert_awaited_once_with("sk-account-b")
            self.assertEqual(source_b, "live")
            self.assertEqual(loaded_b[0]["startingPrice"], "0.200")
            saved = json.loads((Path(self.home.name) / "catalog-cache.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["scope"], catalog.cache_scope(config.get_base_url(), "sk-account-b"))

    async def test_switching_base_url_does_not_reuse_previous_endpoint_cache(self):
        items_a = [{**SAMPLE_MODEL, "startingPrice": "0.010"}]
        items_b = [{**SAMPLE_MODEL, "startingPrice": "0.250"}]

        with mock.patch.dict(
            os.environ,
            {config.ENV_API_KEY: "sk-same-key", config.ENV_BASE_URL: "https://api-a.example"},
        ):
            catalog.write_cache(items_a)

        # Trailing slash normalises to the same base URL scope.
        with mock.patch.dict(
            os.environ,
            {config.ENV_API_KEY: "sk-same-key", config.ENV_BASE_URL: "https://api-a.example/"},
        ):
            with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock()) as live_same:
                loaded_same, source_same, _ = await catalog.load()
            live_same.assert_not_called()
            self.assertEqual(source_same, "cache")
            self.assertEqual(loaded_same[0]["startingPrice"], "0.010")

        with mock.patch.dict(
            os.environ,
            {config.ENV_API_KEY: "sk-same-key", config.ENV_BASE_URL: "https://api-b.example"},
        ):
            with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(return_value=items_b)) as live_b:
                loaded_b, source_b, _ = await catalog.load()
            live_b.assert_awaited_once_with("sk-same-key")
            self.assertEqual(source_b, "live")
            self.assertEqual(loaded_b[0]["startingPrice"], "0.250")
            saved = json.loads((Path(self.home.name) / "catalog-cache.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["scope"], catalog.cache_scope("https://api-b.example", "sk-same-key"))

    async def test_legacy_unscoped_cache_refreshes_live_and_preserves_offline_and_keyless_fallback(self):
        now = int(time.time())
        self._write_disk_cache(now - 30, [SAMPLE_MODEL], include_scope=False)
        refreshed = [{**SAMPLE_MODEL, "displayName": "Scoped Fresh"}]

        # Offline fallback with an API key still returns the saved disk cache.
        with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(side_effect=RuntimeError("offline"))) as live:
            items, source, _ = await catalog.load()
        live.assert_awaited_once_with("sk-test-catalog")
        self.assertEqual(source, "cache")
        self.assertEqual(items, [SAMPLE_MODEL])

        # Keyless startup still reuses the disk cache without calling live API.
        with (
            mock.patch.dict(os.environ, {config.ENV_API_KEY: ""}),
            mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock()) as live_keyless,
        ):
            items, source, _ = await catalog.load()
        live_keyless.assert_not_called()
        self.assertEqual(source, "cache")
        self.assertEqual(items, [SAMPLE_MODEL])

        # With an API key and live reachable, an unscoped cache is refreshed and stamped with scope.
        with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(return_value=refreshed)) as live_ok:
            items, source, _ = await catalog.load()
        live_ok.assert_awaited_once_with("sk-test-catalog")
        self.assertEqual(source, "live")
        self.assertEqual(items, refreshed)
        saved = json.loads((Path(self.home.name) / "catalog-cache.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["scope"], catalog.cache_scope(config.get_base_url(), "sk-test-catalog"))

    async def test_first_start_uses_the_live_list_when_it_comes_soon(self):
        with mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(return_value=[SAMPLE_MODEL])):
            items, source, fetched_at = await catalog.load()
        self.assertEqual((items, source), ([SAMPLE_MODEL], "live"))
        self.assertAlmostEqual(fetched_at, time.time(), delta=5)
        self.assertEqual((await catalog.load())[1], "cache")

    async def test_first_start_does_not_wait_for_a_slow_api_and_keeps_its_answer_for_the_next(self):
        answer = asyncio.Event()

        async def slow(api_key):
            await answer.wait()
            return [SAMPLE_MODEL]

        with (
            mock.patch.object(catalog, "fetch_live", new=slow),
            mock.patch.object(catalog, "FIRST_START_WAIT_SECONDS", 0.01),
        ):
            with self.assertLogs("spicyapi", "WARNING") as logs:
                items, source, _ = await catalog.load()
            self.assertEqual(source, "snapshot")
            self.assertGreater(len(items), 1)
            self.assertIn("slow to load", logs.output[0])

            (background,) = catalog._background
            answer.set()
            await background
            await asyncio.sleep(0)
        self.assertEqual(len(catalog._background), 0)
        self.assertEqual((await catalog.load())[:2], ([SAMPLE_MODEL], "cache"))

    async def test_first_start_falls_back_when_the_api_fails_soon_or_late(self):
        with (
            mock.patch.object(catalog, "fetch_live", new=mock.AsyncMock(side_effect=RuntimeError("offline"))),
            self.assertLogs("spicyapi", "WARNING"),
        ):
            self.assertEqual((await catalog.load())[1], "snapshot")

        async def fails_late(api_key):
            await asyncio.sleep(0.05)
            raise RuntimeError("offline")

        with (
            mock.patch.object(catalog, "fetch_live", new=fails_late),
            mock.patch.object(catalog, "FIRST_START_WAIT_SECONDS", 0.01),
            self.assertLogs("spicyapi", "WARNING") as logs,
        ):
            self.assertEqual((await catalog.load())[1], "snapshot")
            await asyncio.wait(set(catalog._background))
            await asyncio.sleep(0)
        self.assertIn("in the background (offline)", logs.output[-1])

    async def test_a_refresh_and_a_start_with_a_saved_list_wait_for_the_answer(self):
        async def slow(api_key):
            await asyncio.sleep(0.05)
            return [SAMPLE_MODEL]

        with (
            mock.patch.object(catalog, "fetch_live", new=slow),
            mock.patch.object(catalog, "FIRST_START_WAIT_SECONDS", 0.01),
        ):
            self.assertEqual((await catalog.load(force_refresh=True))[1], "live")
            self._write_disk_cache(0, [SAMPLE_MODEL])
            self.assertEqual((await catalog.load())[1], "live")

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
