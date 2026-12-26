"""The HTTP client against a local fake of the API. Needs aiohttp, which ComfyUI ships."""

from __future__ import annotations

import asyncio
import email.utils
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer
except ImportError:  # pragma: no cover - only when run outside a ComfyUI environment
    aiohttp = None
    web = None

if web is not None:
    from spicyapi_nodes import client as client_mod
    from spicyapi_nodes.client import (
        SHARED_CONNECTOR_LIMIT,
        SHARED_KEEPALIVE_TIMEOUT,
        SpicyApiError,
        SpicyClient,
        _parse_retry_after,
        _poll_delay,
        _retry_delay,
        close_shared_session,
        get_shared_session,
    )


def envelope(data, code=200, status=200, **headers):
    body = {"code": code, "msg": "success" if code == 200 else f"failed {code}", "data": data, "request_id": "req_test"}
    return web.json_response(body, status=status, headers=headers)


@unittest.skipIf(web is None, "aiohttp is not installed")
class ClientTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # The client honours HTTP(S)_PROXY like any aiohttp client; the fake server is local.
        for name in ("NO_PROXY", "no_proxy"):
            previous = os.environ.get(name)
            os.environ[name] = "127.0.0.1,localhost"
            self.addCleanup(lambda n=name, v=previous: os.environ.pop(n) if v is None else os.environ.__setitem__(n, v))
        self.calls = {}
        self.seen_keys = []
        self.put_meta = []
        self.download_url_bodies = []
        self.chat_bodies = []
        app = web.Application()
        app.router.add_get("/api/v1/models", self.models)
        app.router.add_post("/api/v1/jobs/createTask", self.create)
        app.router.add_post("/api/v1/common/upload-url", self.ticket)
        app.router.add_put("/storage/object", self.put)
        app.router.add_post("/api/v1/files/{file_id}/commit", self.commit)
        app.router.add_get("/api/v1/jobs/recordInfo", self.record)
        app.router.add_post("/api/v1/common/download-url", self.download_url)
        app.router.add_get("/downloads/{name}", self.download_blob)
        app.router.add_post("/v1/chat/completions", self.chat)
        self.server = TestServer(app)
        await self.server.start_server()
        self.base = str(self.server.make_url("")).rstrip("/")
        self.client = SpicyClient("sk-test", self.base)

    async def asyncTearDown(self):
        await self.client.close()
        await close_shared_session()
        await self.server.close()

    def count(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def models(self, request):
        assert request.headers["Authorization"] == "Bearer sk-test"
        assert request.headers["User-Agent"].startswith("SpicyAPI-ComfyUI/")
        if self.count("models") == 1:
            return envelope(None, code=503, status=503, **{"Retry-After": "0"})
        return envelope({"items": [{"model": "a/b/c"}], "total": 1})

    async def create(self, request):
        self.seen_keys.append(request.headers.get("Idempotency-Key"))
        body = await request.json()
        if body["model"] == "always/refunded/x":
            return envelope(None, code=50302, status=503)
        if self.count("create") == 1:
            return envelope(None, code=503, status=503, **{"Retry-After": "0"})
        return envelope({"taskId": "job_1", "state": "queued"})

    async def ticket(self, request):
        self.count("ticket")
        body = await request.json()
        return envelope(
            {
                "fileId": "fil_1",
                "uploadUrl": f"{self.base}/storage/object",
                "method": "PUT",
                "headers": {"Content-Type": body["contentType"], "X-Signed": "yes"},
                "maxBytes": 4096,
            }
        )

    async def put(self, request):
        data = await request.read()
        self.put_meta.append(
            {
                "content_type": request.headers.get("Content-Type"),
                "content_length": request.headers.get("Content-Length"),
                "transfer_encoding": request.headers.get("Transfer-Encoding"),
                "x_signed": request.headers.get("X-Signed"),
                "has_auth": "Authorization" in request.headers,
                "data": data,
            }
        )
        ok = request.headers.get("X-Signed") == "yes" and "Authorization" not in request.headers
        return web.Response(status=200 if ok else 403)

    async def commit(self, request):
        return envelope({"uri": f"spicy://f/{request.match_info['file_id']}"})

    async def record(self, request):
        task_id = request.query.get("taskId")
        if task_id == "job_rate_limit":
            if self.count("record_rl") == 1:
                return envelope(None, code=429, status=429, **{"Retry-After": "5"})
            return envelope({"taskId": task_id, "state": "succeeded", "output": {"assets": []}})
        n = self.count("record")
        asset = {"mime": "image/png", "pending": True} if n == 1 else {"mime": "image/png", "url": "https://x/y.png"}
        return envelope({"taskId": "job_1", "state": "succeeded", "output": {"assets": [asset]}})

    async def download_url(self, request):
        body = await request.json()
        self.download_url_bodies.append(body)
        if not body.get("taskId") or "url" in body:
            return envelope(None, code=400, status=400)
        resp = {
            "key": body.get("key") or "out_0",
            "url": f"{self.base}/downloads/out.mp4",
            "expiresAt": "2099-01-01T00:00:00Z",
        }
        if body.get("download"):
            resp["filename"] = "seedance-out.mp4"
        return envelope(resp)

    async def download_blob(self, request):
        name = request.match_info["name"]
        if name == "flaky.bin":
            if self.count("dl_flaky") == 1:
                return web.Response(status=503, headers={"Retry-After": "0"})
            return web.Response(body=b"0123456789" * 100)
        if name == "stream_big.bin":
            resp = web.StreamResponse(status=200, headers={"Content-Type": "application/octet-stream"})
            await resp.prepare(request)
            for _ in range(5):
                await resp.write(b"x" * 100)
            await resp.write_eof()
            return resp
        return web.Response(body=b"video-payload-bytes")

    async def chat(self, request):
        body = await request.json()
        self.chat_bodies.append(body)
        model = body.get("model")
        if model == "chat/sse":
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
            await resp.prepare(request)
            await resp.write(b": keep-alive\n\n")
            chunk1 = {
                "id": "chatcmpl_1",
                "model": "chat/sse",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "step 1 "}}],
            }
            chunk2 = {
                "id": "chatcmpl_1",
                "model": "chat/sse",
                "created": 1700000000,
                "choices": [{"index": 0, "delta": {"reasoning_content": "step 2", "content": "Hello "}}],
            }
            # Split a multi-byte UTF-8 sequence ("caf\xc3\xa9") across two TCP writes.
            raw_chunk3 = (
                "data: "
                + json.dumps(
                    {
                        "id": "chatcmpl_1",
                        "model": "chat/sse",
                        "choices": [{"index": 0, "delta": {"content": "caf\u00e9"}, "finish_reason": "stop"}],
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            ).encode("utf-8")
            usage_chunk = {
                "id": "chatcmpl_1",
                "model": "chat/sse",
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            }
            await resp.write(f"data: {json.dumps(chunk1)}\n\n".encode())
            await resp.write(b": ping\n")
            await resp.write(f"data: {json.dumps(chunk2)}\n\n".encode())
            split_at = raw_chunk3.index(b"\xc3") + 1
            await resp.write(raw_chunk3[:split_at])
            await resp.write(raw_chunk3[split_at:])
            await resp.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        if model == "chat/json-fallback":
            # Include leading keepalive newlines before JSON.
            raw = b"\n\n" + json.dumps(
                {
                    "id": "chatcmpl_json",
                    "object": "chat.completion",
                    "model": "chat/json-fallback",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from json"}}],
                    "usage": {"total_tokens": 9},
                }
            ).encode()
            return web.Response(status=200, body=raw, content_type="application/json")
        if model == "chat/keepalive-error":
            raw = b"\n\n" + json.dumps(
                {"error": {"message": "upstream failed and refunded", "code": 50302}, "request_id": "req_ka"}
            ).encode()
            return web.Response(
                status=200, body=raw, content_type="application/json", headers={"X-Spicy-Keepalive": "1"}
            )
        if model == "chat/refunded-50302":
            self.count("chat_50302")
            return web.json_response(
                {"error": {"message": "refunded", "code": 50302}, "request_id": "req_50302"},
                status=503,
            )
        if model == "chat/retry-after-http-date":
            if self.count("chat_ra") == 1:
                future = email.utils.formatdate(time.time() + 10, usegmt=True)
                return web.json_response(
                    {"error": {"message": "busy", "code": 429}},
                    status=429,
                    headers={"Retry-After": future},
                )
            return web.json_response(
                {
                    "id": "chatcmpl_ok",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered"}}],
                }
            )
        if model == "chat/sse-midstream-error":
            self.count("chat_mid_err")
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"error":{"message":"stream aborted","code":50302}}\n\n')
            await resp.write_eof()
            return resp
        return web.json_response({"error": {"message": "unknown model"}}, status=404)

    async def test_retries_a_503_then_succeeds(self):
        items = await self.client.list_models()
        self.assertEqual(items, [{"model": "a/b/c"}])
        self.assertEqual(self.calls["models"], 2)

    async def test_resend_keeps_the_idempotency_key(self):
        task = await self.client.create_task("m/x/y", {"prompt": "p"}, idempotency_key="key-1")
        self.assertEqual(task["taskId"], "job_1")
        self.assertEqual(self.seen_keys, ["key-1", "key-1"])

    async def test_refunded_failure_is_not_replayed(self):
        with self.assertRaises(SpicyApiError) as caught:
            await self.client.create_task("always/refunded/x", {}, idempotency_key="key-2")
        self.assertEqual(caught.exception.code, 50302)
        self.assertEqual(self.seen_keys, ["key-2"])
        self.assertIn("refunded", caught.exception.recovery)

    async def test_upload_sends_ticket_headers_and_no_key(self):
        uri = await self.client.upload(b"\x89PNG-bytes", "image/png")
        self.assertEqual(uri, "spicy://f/fil_1")
        self.assertEqual(len(self.put_meta), 1)
        self.assertEqual(self.put_meta[0]["content_type"], "image/png")
        self.assertFalse(self.put_meta[0]["has_auth"])
        self.assertEqual(self.put_meta[0]["data"], b"\x89PNG-bytes")

    async def test_upload_refuses_oversized_bytes(self):
        with self.assertRaises(SpicyApiError):
            await self.client.upload(b"x" * 8192, "image/png")

    async def test_upload_file_streams_in_chunks_with_content_length(self):
        payload = b"chunked-file-content-" * 150
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(payload)
            path = Path(handle.name)
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        with mock.patch.object(client_mod, "UPLOAD_CHUNK_BYTES", 256):
            uri = await self.client.upload_file(path, "application/pdf")

        self.assertEqual(uri, "spicy://f/fil_1")
        self.assertEqual(len(self.put_meta), 1)
        meta = self.put_meta[0]
        self.assertEqual(meta["content_type"], "application/pdf")
        self.assertEqual(meta["content_length"], str(len(payload)))
        self.assertIsNone(meta["transfer_encoding"])
        self.assertFalse(meta["has_auth"])
        self.assertEqual(meta["data"], payload)

    async def test_upload_file_refuses_oversized_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"z" * 5000)
            path = Path(handle.name)
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        with self.assertRaises(SpicyApiError):
            await self.client.upload_file(path, "application/octet-stream")
        self.assertEqual(self.put_meta, [])

    async def test_wait_skips_pending_assets(self):
        with mock.patch("spicyapi_nodes.client.interruptible_sleep", new=mock.AsyncMock()):
            task = await self.client.wait_for_task("job_1", timeout_seconds=30)
        self.assertEqual(task["output"]["assets"][0]["url"], "https://x/y.png")
        self.assertEqual(self.calls["record"], 2)

    async def test_shared_session_reused_and_not_closed_by_context_manager(self):
        async with SpicyClient("sk-test", self.base) as first:
            s1 = first._session_or_new()
            await first.create_task("m/x/y", {"prompt": "p"}, idempotency_key="pool-1")
        self.assertFalse(s1.closed)
        self.assertEqual(s1.connector.limit, SHARED_CONNECTOR_LIMIT)
        self.assertEqual(s1.connector._keepalive_timeout, SHARED_KEEPALIVE_TIMEOUT)

        async with SpicyClient("sk-test", self.base) as second:
            s2 = second._session_or_new()
        self.assertIs(s1, s2)
        self.assertIs(s1, get_shared_session())
        self.assertFalse(s1.closed)

        # Custom external session is neither shared nor closed by SpicyClient.
        custom = aiohttp.ClientSession()
        self.addAsyncCleanup(custom.close)
        async with SpicyClient("sk-test", self.base, session=custom) as third:
            self.assertIs(third._session_or_new(), custom)
        self.assertFalse(custom.closed)

        # Dedicated (non-shared) client owns and closes its own session without touching the pool.
        async with SpicyClient("sk-test", self.base, shared_session=False) as dedicated:
            owned = dedicated._session_or_new()
            self.assertIsNot(owned, s1)
            self.assertFalse(owned.closed)
        self.assertTrue(owned.closed)
        self.assertFalse(s1.closed)

    async def test_chat_completion_streams_sse_and_parses_all_fields(self):
        answer = await self.client.chat_completion(
            {"model": "chat/sse", "messages": [{"role": "user", "content": "hi"}]},
            idempotency_key="chat-1",
        )
        self.assertEqual(len(self.chat_bodies), 1)
        self.assertTrue(self.chat_bodies[0]["stream"])
        self.assertEqual(self.chat_bodies[0]["stream_options"], {"include_usage": True})
        self.assertEqual(answer["id"], "chatcmpl_1")
        self.assertEqual(answer["model"], "chat/sse")
        self.assertEqual(answer["created"], 1700000000)
        self.assertEqual(answer["usage"]["total_tokens"], 18)
        choice = answer["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "Hello caf\u00e9")
        self.assertEqual(choice["message"]["reasoning_content"], "step 1 step 2")

    async def test_chat_completion_handles_json_fallback_and_keepalive_error(self):
        answer = await self.client.chat_completion(
            {"model": "chat/json-fallback", "messages": [{"role": "user", "content": "hi"}]},
            idempotency_key="chat-json",
        )
        self.assertEqual(answer["choices"][0]["message"]["content"], "from json")
        self.assertEqual(answer["usage"]["total_tokens"], 9)

        with self.assertRaises(SpicyApiError) as caught:
            await self.client.chat_completion(
                {"model": "chat/keepalive-error", "messages": [{"role": "user", "content": "hi"}]},
                idempotency_key="chat-ka",
            )
        self.assertEqual(caught.exception.code, 50302)
        self.assertEqual(caught.exception.request_id, "req_ka")

    async def test_chat_completion_does_not_retry_50302_http_or_midstream(self):
        with self.assertRaises(SpicyApiError) as caught:
            await self.client.chat_completion(
                {"model": "chat/refunded-50302", "messages": [{"role": "user", "content": "hi"}]},
                idempotency_key="chat-50302",
            )
        self.assertEqual(caught.exception.code, 50302)
        self.assertEqual(self.calls["chat_50302"], 1)

        with self.assertRaises(SpicyApiError) as mid_caught:
            await self.client.chat_completion(
                {"model": "chat/sse-midstream-error", "messages": [{"role": "user", "content": "hi"}]},
                idempotency_key="chat-mid",
            )
        self.assertEqual(mid_caught.exception.code, 50302)
        self.assertEqual(self.calls["chat_mid_err"], 1)

    async def test_chat_completion_respects_http_date_retry_after_with_positive_jitter(self):
        sleeps: list[float] = []

        async def fake_sleep(seconds, _check):
            sleeps.append(seconds)

        with (
            mock.patch("spicyapi_nodes.client.interruptible_sleep", side_effect=fake_sleep),
            mock.patch("spicyapi_nodes.client.random.uniform", return_value=0.15),
        ):
            answer = await self.client.chat_completion(
                {"model": "chat/retry-after-http-date", "messages": [{"role": "user", "content": "hi"}]},
                idempotency_key="chat-ra",
            )
        self.assertEqual(answer["choices"][0]["message"]["content"], "recovered")
        self.assertEqual(len(sleeps), 1)
        # ~10s Retry-After * 1.15 jitter should be well above 9s.
        self.assertGreater(sleeps[0], 9.0)

    async def test_download_url_matches_openapi_contract(self):
        res1 = await self.client.download_url("tsk_123")
        self.assertEqual(res1["key"], "out_0")
        self.assertTrue(res1["url"].endswith("/downloads/out.mp4"))
        self.assertEqual(res1["expiresAt"], "2099-01-01T00:00:00Z")

        res2 = await self.client.download_url("tsk_123", key="video_1", download=True)
        self.assertEqual(res2["key"], "video_1")
        self.assertEqual(res2["filename"], "seedance-out.mp4")

        self.assertEqual(
            self.download_url_bodies,
            [
                {"taskId": "tsk_123"},
                {"taskId": "tsk_123", "key": "video_1", "download": True},
            ],
        )

        with self.assertRaises(ValueError):
            await self.client.download_url("   ")

    async def test_download_to_file_streams_retries_and_enforces_max_bytes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "out.bin"
            with mock.patch("spicyapi_nodes.client.interruptible_sleep", new=mock.AsyncMock()):
                saved = await self.client.download_to_file(f"{self.base}/downloads/flaky.bin", dest)
            self.assertEqual(saved, dest)
            self.assertEqual(dest.read_bytes(), b"0123456789" * 100)
            self.assertEqual(self.calls["dl_flaky"], 2)

            # Enforce max_bytes while streaming chunked response without Content-Length and clean up temp file.
            with self.assertRaises(SpicyApiError):
                await self.client.download_to_file(
                    f"{self.base}/downloads/stream_big.bin",
                    directory=tmpdir,
                    suffix=".mp4",
                    max_bytes=250,
                )
            # Only out.bin should remain; no partial .mp4 temp file leaked.
            self.assertEqual(list(Path(tmpdir).iterdir()), [dest])

    async def test_wait_for_task_and_workflow_apply_jitter_and_preserve_retry_after(self):
        sleeps: list[float] = []

        async def fake_sleep(seconds, _check):
            sleeps.append(seconds)

        # Simulate get_task exhausting inner retries and surfacing a 429 with retry_after=12.0.
        task_results = iter(
            [
                SpicyApiError("rate limited", status=429, retry_after=12.0),
                {"taskId": "t1", "state": "running"},
                {"taskId": "t1", "state": "succeeded", "output": {"assets": []}},
            ]
        )

        async def fake_get_task(_task_id):
            nxt = next(task_results)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with (
            mock.patch.object(self.client, "get_task", side_effect=fake_get_task),
            mock.patch("spicyapi_nodes.client.interruptible_sleep", side_effect=fake_sleep),
            mock.patch("spicyapi_nodes.client.random.uniform", side_effect=[0.1, 1.1]),
        ):
            final = await self.client.wait_for_task("t1", timeout_seconds=60)

        self.assertEqual(final["state"], "succeeded")
        self.assertEqual(len(sleeps), 2)
        # First poll got retry_after=12.0 with +10% positive jitter -> 13.2s.
        self.assertAlmostEqual(sleeps[0], 13.2, places=6)
        # Second poll used interval=3.0 with 1.1 jitter -> 3.3s.
        self.assertAlmostEqual(sleeps[1], 3.3, places=6)

        # Verify wait_for_workflow preserves retry_after identically.
        wf_sleeps: list[float] = []

        async def fake_wf_sleep(seconds, _check):
            wf_sleeps.append(seconds)

        wf_results = iter(
            [
                SpicyApiError("unavailable", status=503, retry_after=7.0),
                {"workflowId": "w1", "state": "succeeded", "output": {"assets": []}},
            ]
        )

        async def fake_get_workflow(_wf_id):
            nxt = next(wf_results)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with (
            mock.patch.object(self.client, "get_workflow", side_effect=fake_get_workflow),
            mock.patch("spicyapi_nodes.client.interruptible_sleep", side_effect=fake_wf_sleep),
            mock.patch("spicyapi_nodes.client.random.uniform", return_value=0.2),
        ):
            final_wf = await self.client.wait_for_workflow("w1", timeout_seconds=60)

        self.assertEqual(final_wf["state"], "succeeded")
        self.assertEqual(len(wf_sleeps), 1)
        self.assertAlmostEqual(wf_sleeps[0], 8.4, places=6)


@unittest.skipIf(web is None, "aiohttp is not installed")
class EventLoopTransitionTest(unittest.TestCase):
    def test_multiple_asyncio_run_loops_switch_shared_session_safely(self):
        # Hold references to the session objects themselves so CPython cannot reuse a freed
        # memory address across asyncio.run() calls when checking identity.
        seen_sessions: list[object] = []

        async def run_once(close_before_exit: bool) -> None:
            session = get_shared_session()
            self.assertFalse(session.closed)
            seen_sessions.append(session)
            self.assertIs(get_shared_session(), session)
            if close_before_exit:
                await close_shared_session()

        # First loop closes cleanly; second loop does not close explicitly; third must still recover cleanly.
        asyncio.run(run_once(True))
        asyncio.run(run_once(False))
        asyncio.run(run_once(True))
        self.assertEqual(len(seen_sessions), 3)
        self.assertIsNot(seen_sessions[0], seen_sessions[1])
        self.assertIsNot(seen_sessions[1], seen_sessions[2])
        self.assertIsNot(seen_sessions[0], seen_sessions[2])
        self.assertTrue(seen_sessions[0].closed)
        self.assertTrue(seen_sessions[2].closed)


@unittest.skipIf(web is None, "aiohttp is not installed")
class RetryAfterAndJitterTest(unittest.TestCase):
    def test_parse_retry_after_seconds_and_http_date(self):
        self.assertIsNone(_parse_retry_after(None))
        self.assertIsNone(_parse_retry_after(""))
        self.assertIsNone(_parse_retry_after("not-a-date"))
        self.assertIsNone(_parse_retry_after("NaN"))
        self.assertIsNone(_parse_retry_after("inf"))
        self.assertEqual(_parse_retry_after("0"), 0.0)
        self.assertEqual(_parse_retry_after("-5"), 0.0)
        self.assertEqual(_parse_retry_after("4.5"), 4.5)

        past = email.utils.formatdate(time.time() - 60, usegmt=True)
        self.assertEqual(_parse_retry_after(past), 0.0)

        future = email.utils.formatdate(time.time() + 30, usegmt=True)
        parsed = _parse_retry_after(future)
        self.assertIsNotNone(parsed)
        self.assertGreater(parsed, 25.0)
        self.assertLessEqual(parsed, 32.0)

    def test_retry_and_poll_delay_jitter_bounds(self):
        for _ in range(50):
            delay = _poll_delay(5.0)
            self.assertGreaterEqual(delay, 4.0)
            self.assertLessEqual(delay, 6.0)

            ra_delay = _poll_delay(2.0, retry_after=10.0)
            self.assertGreaterEqual(ra_delay, 10.0)
            self.assertLessEqual(ra_delay, 12.0)

            small_ra = _poll_delay(5.0, retry_after=1.0)
            self.assertGreaterEqual(small_ra, 5.0)

            retry_ra = _retry_delay(0, 6.0)
            self.assertGreaterEqual(retry_ra, 6.0)
            self.assertLessEqual(retry_ra, 7.2)


@unittest.skipIf(web is None, "aiohttp is not installed")
class KeyCheckTest(unittest.TestCase):
    def test_only_an_invalid_key_is_refused(self):
        from spicyapi_nodes.routes import _key_was_refused

        self.assertTrue(_key_was_refused(SpicyApiError("bad key", status=401)))
        self.assertFalse(_key_was_refused(SpicyApiError("no read_balance", status=403)))
        self.assertFalse(_key_was_refused(SpicyApiError("server error", status=500)))


if __name__ == "__main__":
    unittest.main()
