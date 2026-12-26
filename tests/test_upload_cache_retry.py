"""Tests for automatic upload-cache invalidation and retry on expired/spent reference assets."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import types
import unittest
from unittest import mock

try:
    import aiohttp  # noqa: F401
except ImportError:  # pragma: no cover
    aiohttp = None

if aiohttp is not None:
    from spicyapi_nodes.client import SpicyApiError, SpicyClient, close_shared_session
    from spicyapi_nodes.fields import FieldSpec, OutputPlan


def _install_comfy_stubs(test: unittest.TestCase):
    class _Input:
        def __init__(self, kind, name, **kwargs):
            self.kind = kind
            self.name = name
            self.kwargs = kwargs

    class _Output:
        def __init__(self, kind, name, **kwargs):
            self.kind = kind
            self.name = name
            self.kwargs = kwargs

    def _make_type(kind):
        return types.SimpleNamespace(
            Input=lambda name, **kw: _Input(kind, name, **kw),
            Output=lambda name, **kw: _Output(kind, name, **kw),
        )

    class _Schema:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _ComfyNode:
        hidden = None

        @classmethod
        def GET_SCHEMA(cls):
            return cls.define_schema()

    class _NodeOutput:
        def __init__(self, *values):
            self.values = values

    class _ExecutionBlocker:
        def __init__(self, message):
            self.message = message

    io_stub = types.SimpleNamespace(
        ComfyNode=_ComfyNode,
        Schema=_Schema,
        NodeOutput=_NodeOutput,
        Custom=lambda kind: _make_type(kind),
        Image=_make_type("image"),
        Video=_make_type("video"),
        Audio=_make_type("audio"),
        Mask=_make_type("mask"),
        Combo=_make_type("combo"),
        String=_make_type("string"),
        Int=_make_type("int"),
        Float=_make_type("float"),
        Boolean=_make_type("bool"),
        Autogrow=types.SimpleNamespace(
            Input=lambda name, **kw: _Input("autogrow", name, **kw),
            TemplatePrefix=lambda *a, **kw: (a, kw),
        ),
        Hidden=types.SimpleNamespace(unique_id="unique_id"),
        ControlAfterGenerate=types.SimpleNamespace(fixed="fixed"),
        NumberDisplay=types.SimpleNamespace(slider="slider"),
    )

    comfy_api = types.ModuleType("comfy_api")
    comfy_api_latest = types.ModuleType("comfy_api.latest")
    comfy_api_latest.io = io_stub
    comfy_exec = types.ModuleType("comfy_execution")
    comfy_exec_utils = types.ModuleType("comfy_execution.graph_utils")
    comfy_exec_utils.ExecutionBlocker = _ExecutionBlocker
    media_stub = types.ModuleType("spicyapi_nodes.media")
    media_stub.decode_video = lambda blob: {"decoded_video": blob}
    media_stub.decode_images = lambda blobs: ({"decoded_images": blobs}, None)
    media_stub.split_image_batch = lambda img: [img] if img is not None else []
    media_stub.encode_image = lambda img: (b"img-bytes", "image/png")
    media_stub.encode_video = lambda vid: (b"vid-bytes", "video/mp4")

    patch = mock.patch.dict(
        sys.modules,
        {
            "comfy_api": comfy_api,
            "comfy_api.latest": comfy_api_latest,
            "comfy_execution": comfy_exec,
            "comfy_execution.graph_utils": comfy_exec_utils,
            "spicyapi_nodes.media": media_stub,
        },
    )
    patch.start()
    test.addCleanup(patch.stop)
    sys.modules.pop("spicyapi_nodes.nodes", None)
    import spicyapi_nodes.nodes as nodes_mod

    test.addCleanup(lambda: sys.modules.pop("spicyapi_nodes.nodes", None))
    nodes_mod._upload_cache.clear()
    test.addCleanup(nodes_mod._upload_cache.clear)
    return nodes_mod


@unittest.skipIf(aiohttp is None, "aiohttp is not installed")
class UploadCacheRetryTest(unittest.IsolatedAsyncioTestCase):
    async def test_run_model_evicts_and_reuploads_when_quote_rejects_spent_cached_asset(self):
        nodes = _install_comfy_stubs(self)
        upload_uris = iter(["spicy://f/fil_1", "spicy://f/fil_2"])
        quoted_payloads: list[dict] = []
        created_payloads: list[dict] = []

        class FakeClient:
            def __init__(self, api_key, base_url, interrupt_check=None):
                self.api_key = api_key

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def upload(self, data, content_type):
                return next(upload_uris)

            async def quote(self, model_id, payload):
                quoted_payloads.append(dict(payload))
                if payload["reference_image_urls"] == ["spicy://f/fil_1"] and len(quoted_payloads) >= 2:
                    # Simulate delete-after-use: fil_1 was spent after the first run.
                    raise SpicyApiError("Reference asset is not ready yet or has expired", status=400, code=400)
                return {"quoteId": f"q_{len(quoted_payloads)}", "estimatedCost": "0.04"}

            async def create_task(self, model_id, payload, **kwargs):
                created_payloads.append(dict(payload))
                return {"taskId": f"tsk_{len(created_payloads)}"}

            async def wait_for_task(self, task_id, **kwargs):
                return {
                    "taskId": task_id,
                    "state": "succeeded",
                    "settled": True,
                    "cost": "0.04",
                    "output": {"assets": [{"mime": "image/png", "url": "https://files.test/out.png"}]},
                }

            async def download(self, url):
                return b"png-bytes"

        spec_refs = FieldSpec(name="reference_image_urls", label="reference images", kind="images", required=True)
        spec_prompt = FieldSpec(name="prompt", label="prompt", kind="string", required=True)
        model = {"model": "bytedance/seedream-5.5/edit"}
        plan = OutputPlan(primary="image", alpha=False, last_frame=False)

        with (
            mock.patch.object(nodes, "SpicyClient", FakeClient),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
            mock.patch.object(nodes.config, "get_base_url", return_value="https://api.test"),
            mock.patch.object(nodes.config, "get_max_cost_per_run", return_value=None),
            mock.patch.object(nodes.media, "split_image_batch", side_effect=lambda x: [x]),
            mock.patch.object(nodes.media, "encode_image", return_value=(b"same-image-bytes", "image/png")),
            mock.patch.object(nodes.media, "decode_images", return_value=("IMG", None)),
        ):
            # First run: fresh upload fil_1 -> succeeds and caches fil_1.
            out1 = await nodes.run_model(
                model, [spec_refs, spec_prompt], plan, "n1", {"reference_image_urls": {"r0": "img"}, "prompt": "a"}
            )
            self.assertEqual(out1, ["IMG", "tsk_1"])
            # Second consecutive run: hits cached fil_1 -> quote 400 -> evicts, re-uploads fil_2, retries & succeeds.
            out2 = await nodes.run_model(
                model, [spec_refs, spec_prompt], plan, "n1", {"reference_image_urls": {"r0": "img"}, "prompt": "b"}
            )
            self.assertEqual(out2, ["IMG", "tsk_2"])

        self.assertEqual(
            [p["reference_image_urls"] for p in quoted_payloads],
            [["spicy://f/fil_1"], ["spicy://f/fil_1"], ["spicy://f/fil_2"]],
        )
        self.assertEqual(
            [p["reference_image_urls"] for p in created_payloads],
            [["spicy://f/fil_1"], ["spicy://f/fil_2"]],
        )

    async def test_run_model_retries_with_new_idempotency_key_when_submit_rejects_cached_asset(self):
        nodes = _install_comfy_stubs(self)
        upload_uris = iter(["spicy://f/fil_old", "spicy://f/fil_new"])
        seen_keys: list[str] = []

        class FakeClient:
            def __init__(self, api_key, base_url, interrupt_check=None):
                self.api_key = api_key

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def upload(self, data, content_type):
                return next(upload_uris)

            async def quote(self, model_id, payload):
                return {"quoteId": "q_1", "estimatedCost": "0.04"}

            async def create_task(self, model_id, payload, **kwargs):
                seen_keys.append(kwargs["idempotency_key"])
                if payload["image_url"] == "spicy://f/fil_old":
                    raise SpicyApiError("localized expired reference asset error", status=400, code=400)
                return {"taskId": "tsk_ok"}

            async def wait_for_task(self, task_id, **kwargs):
                return {
                    "taskId": task_id,
                    "state": "succeeded",
                    "settled": True,
                    "cost": "0.04",
                    "output": {"assets": [{"mime": "image/png", "url": "https://files.test/out.png"}]},
                }

            async def download(self, url):
                return b"png-bytes"

        spec_img = FieldSpec(name="image_url", label="image", kind="image", required=True)
        model = {"model": "google/nano-banana-3/edit"}
        plan = OutputPlan(primary="image", alpha=False, last_frame=False)

        with (
            mock.patch.object(nodes, "SpicyClient", FakeClient),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
            mock.patch.object(nodes.config, "get_base_url", return_value="https://api.test"),
            mock.patch.object(nodes.config, "get_max_cost_per_run", return_value=None),
            mock.patch.object(nodes.media, "split_image_batch", side_effect=lambda x: [x]),
            mock.patch.object(nodes.media, "encode_image", return_value=(b"img-bytes", "image/png")),
            mock.patch.object(nodes.media, "decode_images", return_value=("IMG", None)),
        ):
            # Seed cache with fil_old from an earlier run.
            fake = FakeClient("sp_live_test", "https://api.test")
            self.assertEqual(await nodes._upload(fake, b"img-bytes", "image/png"), "spicy://f/fil_old")

            out = await nodes.run_model(model, [spec_img], plan, "n2", {"image_url": "img"})
            self.assertEqual(out, ["IMG", "tsk_ok"])

        self.assertEqual(len(seen_keys), 2)
        self.assertNotEqual(seen_keys[0], seen_keys[1])

    async def test_run_model_does_not_retry_40004_or_loop_on_fresh_upload_400(self):
        nodes = _install_comfy_stubs(self)
        uploads = 0
        quotes = 0

        class FakeClient:
            def __init__(self, api_key, base_url, interrupt_check=None):
                self.api_key = api_key

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def upload(self, data, content_type):
                nonlocal uploads
                uploads += 1
                return f"spicy://f/fil_{uploads}"

            async def quote(self, model_id, payload):
                nonlocal quotes
                quotes += 1
                if model_id == "m/bad-combo":
                    raise SpicyApiError("unsupported combo", status=400, code=40004)
                raise SpicyApiError("bad prompt parameter", status=400, code=400)

        spec_img = FieldSpec(name="image_url", label="image", kind="image", required=True)
        plan = OutputPlan(primary="image", alpha=False, last_frame=False)

        with (
            mock.patch.object(nodes, "SpicyClient", FakeClient),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
            mock.patch.object(nodes.config, "get_base_url", return_value="https://api.test"),
            mock.patch.object(nodes.config, "get_max_cost_per_run", return_value=None),
            mock.patch.object(nodes.media, "split_image_batch", side_effect=lambda x: [x]),
            mock.patch.object(nodes.media, "encode_image", return_value=(b"img-bytes", "image/png")),
        ):
            # Pre-seed cache with fil_1.
            fake = FakeClient("sp_live_test", "https://api.test")
            await nodes._upload(fake, b"img-bytes", "image/png")
            self.assertEqual(uploads, 1)

            # 40004 must never trigger a re-upload.
            with self.assertRaises(SpicyApiError) as ctx1:
                await nodes.run_model({"model": "m/bad-combo"}, [spec_img], plan, "n3", {"image_url": "img"})
            self.assertEqual(ctx1.exception.code, 40004)
            self.assertEqual(uploads, 1)
            self.assertEqual(quotes, 1)

            # Plain 400 on cached upload retries exactly once, then raises without looping.
            with self.assertRaises(SpicyApiError) as ctx2:
                await nodes.run_model({"model": "m/bad-prompt"}, [spec_img], plan, "n3", {"image_url": "img"})
            self.assertEqual(ctx2.exception.code, 400)
            self.assertEqual(uploads, 2)
            self.assertEqual(quotes, 3)

    async def test_workflow_and_chat_evict_and_reupload_on_stale_cached_asset(self):
        nodes = _install_comfy_stubs(self)
        upload_uris = iter(["spicy://f/wf_old", "spicy://f/wf_new", "spicy://f/chat_old", "spicy://f/chat_new"])
        workflow_urls: list[str] = []
        chat_urls: list[str] = []

        class FakeClient:
            def __init__(self, api_key, base_url, interrupt_check=None):
                self.api_key = api_key

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def upload(self, data, content_type):
                return next(upload_uris)

            async def run_workflow(self, preset, payload, *, idempotency_key):
                workflow_urls.append(payload["image_url"])
                if payload["image_url"] == "spicy://f/wf_old":
                    raise SpicyApiError("Reference asset is not ready yet or has expired", status=400, code=400)
                return {"workflowId": "wfr_ok"}

            async def wait_for_workflow(self, workflow_id, **kwargs):
                return {
                    "workflowId": workflow_id,
                    "state": "succeeded",
                    "output": {"assets": [{"mime": "image/png", "url": "https://files.test/out.png"}]},
                }

            async def download(self, url):
                return b"png-bytes"

            async def chat_completion(self, body, *, idempotency_key):
                url = body["messages"][0]["content"][1]["image_url"]["url"]
                chat_urls.append(url)
                if url == "spicy://f/chat_old":
                    raise SpicyApiError("Reference asset is not ready yet or has expired", status=400, code=None)
                return {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 5}}

        with (
            mock.patch.object(nodes, "SpicyClient", FakeClient),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
            mock.patch.object(nodes.config, "get_base_url", return_value="https://api.test"),
            mock.patch.object(nodes.media, "split_image_batch", side_effect=lambda x: [x]),
            mock.patch.object(nodes.media, "decode_images", return_value=("IMG", None)),
        ):
            fake = FakeClient("sp_live_test", "https://api.test")
            # Seed workflow image cache
            with mock.patch.object(nodes.media, "encode_image", return_value=(b"wf-bytes", "image/png")):
                self.assertEqual(await nodes._upload(fake, b"wf-bytes", "image/png"), "spicy://f/wf_old")
                wf_out = await nodes.run_workflow_preset(
                    preset="image-to-4k-upscale", prompt="upscale", image="img", node_id="n4"
                )
                self.assertEqual(wf_out[3], "wfr_ok")

            # Seed chat image cache
            chat_cls = nodes.make_chat_node([{"model": "deepseek/v4.1-flash/chat"}])
            self.assertIsNotNone(chat_cls)
            with mock.patch.object(nodes.media, "encode_image", return_value=(b"chat-bytes", "image/png")):
                self.assertEqual(await nodes._upload(fake, b"chat-bytes", "image/png"), "spicy://f/chat_old")
                chat_out = await chat_cls.execute(
                    model="deepseek/v4.1-flash/chat",
                    prompt="describe",
                    system="",
                    max_tokens=100,
                    temperature=-1.0,
                    seed=0,
                    images={"image_0": "img"},
                )
                self.assertEqual(chat_out.values, ("ok",))

        self.assertEqual(workflow_urls, ["spicy://f/wf_old", "spicy://f/wf_new"])
        self.assertEqual(chat_urls, ["spicy://f/chat_old", "spicy://f/chat_new"])

    async def test_stale_upload_guard_ignores_maybe_accepted_errors(self):
        nodes = _install_comfy_stubs(self)
        self.assertTrue(nodes._is_stale_upload_error(SpicyApiError("expired", status=400, code=None)))
        self.assertTrue(nodes._is_stale_upload_error(SpicyApiError("expired", status=400, code=400)))
        self.assertFalse(
            nodes._is_stale_upload_error(SpicyApiError("already used", status=400, code=None, maybe_accepted=True))
        )
        self.assertFalse(
            nodes._is_stale_upload_error(SpicyApiError("already used", status=400, code=400, maybe_accepted=True))
        )

    async def test_chat_node_with_cached_image_does_not_retry_or_rebill_on_2xx_sse_disconnect(self):
        nodes = _install_comfy_stubs(self)
        for name in ("NO_PROXY", "no_proxy"):
            previous = os.environ.get(name)
            os.environ[name] = "127.0.0.1,localhost"
            self.addCleanup(lambda n=name, v=previous: os.environ.pop(n) if v is None else os.environ.__setitem__(n, v))

        chat_keys: list[str] = []
        upload_tickets = 0

        async def handle_raw(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal upload_tickets
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                lines = head.decode("latin1").split("\r\n")
                path = lines[0].split(" ")[1]
                headers_map: dict[str, str] = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers_map[k.strip().lower()] = v.strip()
                length = int(headers_map.get("content-length", "0"))
                if length:
                    await reader.readexactly(length)

                if path == "/api/v1/common/upload-url":
                    upload_tickets += 1
                    body = json.dumps({"code": 500, "msg": "should not re-upload"}).encode()
                    writer.write(
                        b"HTTP/1.1 500 Internal Server Error\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Connection: close\r\n"
                        + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                        + body
                    )
                    await writer.drain()
                    return

                chat_keys.append(headers_map.get("idempotency-key", ""))
                chunk = (
                    b'data: {"id":"c_live","choices":[{"index":0,'
                    b'"delta":{"role":"assistant","content":"Half"}}]}\n\n'
                )
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"\r\n"
                    + f"{len(chunk):x}\r\n".encode("ascii")
                    + chunk
                    + b"\r\n"
                )
                await writer.drain()
            finally:
                # Disconnect mid-stream without sending chunked EOF or [DONE].
                writer.close()
                await writer.wait_closed()

        raw_server = await asyncio.start_server(handle_raw, "127.0.0.1", 0)
        port = raw_server.sockets[0].getsockname()[1]
        base_url = f"http://127.0.0.1:{port}"
        self.addAsyncCleanup(close_shared_session)
        self.addAsyncCleanup(raw_server.wait_closed)
        self.addCleanup(raw_server.close)

        # Pre-seed the upload cache so the chat node hits a cached image URI.
        class _SeedClient:
            def __init__(self) -> None:
                self.api_key = "sp_live_test"
                self.base_url = base_url

            async def upload(self, data: bytes, content_type: str) -> str:
                return "spicy://f/cached_chat_img"

        await nodes._upload(_SeedClient(), b"img-bytes", "image/png")

        chat_cls = nodes.make_chat_node([{"model": "deepseek/v4.1-flash/chat"}])
        self.assertIsNotNone(chat_cls)
        with (
            mock.patch.object(nodes, "SpicyClient", SpicyClient),
            mock.patch.object(nodes, "_interrupt_check", return_value=None),
            mock.patch("spicyapi_nodes.client.interruptible_sleep", new=mock.AsyncMock()),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
            mock.patch.object(nodes.config, "get_base_url", return_value=base_url),
            self.assertRaises(SpicyApiError) as caught,
        ):
            await chat_cls.execute(
                model="deepseek/v4.1-flash/chat",
                prompt="describe this image",
                system="",
                max_tokens=100,
                temperature=-1.0,
                seed=0,
                images={"image_0": "img"},
            )

        self.assertEqual(len(chat_keys), 1)
        self.assertEqual(upload_tickets, 0)
        self.assertTrue(caught.exception.maybe_accepted)
        self.assertIn("billed", str(caught.exception))

    async def test_chat_node_with_cached_image_does_not_rebill_on_400_after_network_disconnect(self):
        nodes = _install_comfy_stubs(self)
        for name in ("NO_PROXY", "no_proxy"):
            previous = os.environ.get(name)
            os.environ[name] = "127.0.0.1,localhost"
            self.addCleanup(lambda n=name, v=previous: os.environ.pop(n) if v is None else os.environ.__setitem__(n, v))

        chat_keys: list[str] = []
        upload_tickets = 0

        async def handle_raw(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal upload_tickets
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                lines = head.decode("latin1").split("\r\n")
                path = lines[0].split(" ")[1]
                headers_map: dict[str, str] = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers_map[k.strip().lower()] = v.strip()
                length = int(headers_map.get("content-length", "0"))
                if length:
                    await reader.readexactly(length)

                if path == "/api/v1/common/upload-url":
                    upload_tickets += 1
                    body = json.dumps({"code": 500, "msg": "must not re-upload"}).encode()
                    writer.write(
                        b"HTTP/1.1 500 Internal Server Error\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Connection: close\r\n"
                        + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                        + body
                    )
                    await writer.drain()
                    return

                chat_keys.append(headers_map.get("idempotency-key", ""))
                if len(chat_keys) == 1:
                    # Drop the connection before responding (server accepted and billed).
                    return
                body = json.dumps(
                    {"error": {"type": "invalid_request_error", "code": "invalid_request", "message": "already used"}}
                ).encode()
                writer.write(
                    b"HTTP/1.1 400 Bad Request\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Connection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        raw_server = await asyncio.start_server(handle_raw, "127.0.0.1", 0)
        port = raw_server.sockets[0].getsockname()[1]
        base_url = f"http://127.0.0.1:{port}"
        self.addAsyncCleanup(close_shared_session)
        self.addAsyncCleanup(raw_server.wait_closed)
        self.addCleanup(raw_server.close)

        class _SeedClient:
            def __init__(self) -> None:
                self.api_key = "sp_live_test"
                self.base_url = base_url

            async def upload(self, data: bytes, content_type: str) -> str:
                return "spicy://f/cached_chat_img"

        await nodes._upload(_SeedClient(), b"img-bytes", "image/png")

        chat_cls = nodes.make_chat_node([{"model": "deepseek/v4.1-flash/chat"}])
        self.assertIsNotNone(chat_cls)
        with (
            mock.patch.object(nodes, "SpicyClient", SpicyClient),
            mock.patch.object(nodes, "_interrupt_check", return_value=None),
            mock.patch("spicyapi_nodes.client.interruptible_sleep", new=mock.AsyncMock()),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
            mock.patch.object(nodes.config, "get_base_url", return_value=base_url),
            self.assertRaises(SpicyApiError) as caught,
        ):
            await chat_cls.execute(
                model="deepseek/v4.1-flash/chat",
                prompt="describe this image",
                system="",
                max_tokens=100,
                temperature=-1.0,
                seed=0,
                images={"image_0": "img"},
            )

        # Only the initial call and its same-key retry: never a third request under a fresh key.
        self.assertEqual(len(chat_keys), 2)
        self.assertEqual(len(set(chat_keys)), 1)
        self.assertEqual(upload_tickets, 0)
        self.assertEqual(caught.exception.status, 400)
        self.assertTrue(caught.exception.maybe_accepted)

    async def test_chat_node_with_cached_image_does_not_rebill_on_400_after_edge_408_or_5xx(self):
        nodes = _install_comfy_stubs(self)
        for name in ("NO_PROXY", "no_proxy"):
            previous = os.environ.get(name)
            os.environ[name] = "127.0.0.1,localhost"
            self.addCleanup(lambda n=name, v=previous: os.environ.pop(n) if v is None else os.environ.__setitem__(n, v))

        async def run_case(first_status: int, reason: str) -> None:
            nodes._upload_cache.clear()
            chat_keys: list[str] = []
            upload_tickets = 0
            base_url = ""

            async def handle_raw(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                nonlocal upload_tickets
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                    lines = head.decode("latin1").split("\r\n")
                    path = lines[0].split(" ")[1]
                    headers_map: dict[str, str] = {}
                    for line in lines[1:]:
                        if ":" in line:
                            k, v = line.split(":", 1)
                            headers_map[k.strip().lower()] = v.strip()
                    length = int(headers_map.get("content-length", "0"))
                    if length:
                        await reader.readexactly(length)

                    if path == "/api/v1/common/upload-url":
                        upload_tickets += 1
                        ticket_body = json.dumps(
                            {
                                "code": 200,
                                "data": {
                                    "fileId": f"fil_reup_{upload_tickets}",
                                    "method": "PUT",
                                    "uploadUrl": f"{base_url}/upload/{upload_tickets}",
                                    "headers": {"Content-Type": "image/png"},
                                    "maxBytes": 1024 * 1024,
                                },
                            }
                        ).encode()
                        writer.write(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            b"Connection: close\r\n"
                            + f"Content-Length: {len(ticket_body)}\r\n\r\n".encode("ascii")
                            + ticket_body
                        )
                        await writer.drain()
                        return

                    if path.startswith("/upload/"):
                        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        await writer.drain()
                        return

                    if path.startswith("/api/v1/files/") and path.endswith("/commit"):
                        commit_body = json.dumps(
                            {"code": 200, "data": {"uri": f"spicy://f/fil_reup_{upload_tickets}"}}
                        ).encode()
                        writer.write(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            b"Connection: close\r\n"
                            + f"Content-Length: {len(commit_body)}\r\n\r\n".encode("ascii")
                            + commit_body
                        )
                        await writer.drain()
                        return

                    key = headers_map.get("idempotency-key", "")
                    chat_keys.append(key)
                    if len(chat_keys) == 1:
                        edge_body = json.dumps({"error": {"message": reason}}).encode()
                        writer.write(
                            f"HTTP/1.1 {first_status} {reason}\r\n".encode("ascii")
                            + b"Content-Type: application/json\r\n"
                            + b"Connection: close\r\n"
                            + f"Content-Length: {len(edge_body)}\r\n\r\n".encode("ascii")
                            + edge_body
                        )
                        await writer.drain()
                        return

                    if key == chat_keys[0]:
                        replay_body = json.dumps(
                            {
                                "error": {
                                    "type": "invalid_request_error",
                                    "code": "invalid_request",
                                    "message": "Idempotency-Key was already used for another request",
                                }
                            }
                        ).encode()
                        writer.write(
                            b"HTTP/1.1 400 Bad Request\r\n"
                            b"Content-Type: application/json\r\n"
                            b"Connection: close\r\n"
                            + f"Content-Length: {len(replay_body)}\r\n\r\n".encode("ascii")
                            + replay_body
                        )
                        await writer.drain()
                        return

                    # Any second idempotency key would be accepted and billed a second time.
                    second_bill_body = json.dumps(
                        {
                            "id": "chatcmpl_rebilled",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "rebilled"}}],
                        }
                    ).encode()
                    writer.write(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Connection: close\r\n"
                        + f"Content-Length: {len(second_bill_body)}\r\n\r\n".encode("ascii")
                        + second_bill_body
                    )
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            raw_server = await asyncio.start_server(handle_raw, "127.0.0.1", 0)
            port = raw_server.sockets[0].getsockname()[1]
            base_url = f"http://127.0.0.1:{port}"
            try:
                class _SeedClient:
                    def __init__(self) -> None:
                        self.api_key = "sp_live_test"
                        self.base_url = base_url

                    async def upload(self, data: bytes, content_type: str) -> str:
                        return "spicy://f/cached_chat_img"

                await nodes._upload(_SeedClient(), b"img-bytes", "image/png")

                chat_cls = nodes.make_chat_node([{"model": "deepseek/v4.1-flash/chat"}])
                self.assertIsNotNone(chat_cls)
                with (
                    mock.patch.object(nodes, "SpicyClient", SpicyClient),
                    mock.patch.object(nodes, "_interrupt_check", return_value=None),
                    mock.patch("spicyapi_nodes.client.interruptible_sleep", new=mock.AsyncMock()),
                    mock.patch.object(nodes.config, "get_api_key", return_value=("sp_live_test", "file")),
                    mock.patch.object(nodes.config, "get_base_url", return_value=base_url),
                    self.assertRaises(SpicyApiError) as caught,
                ):
                    await chat_cls.execute(
                        model="deepseek/v4.1-flash/chat",
                        prompt="describe this image",
                        system="",
                        max_tokens=100,
                        temperature=-1.0,
                        seed=0,
                        images={"image_0": "img"},
                    )

                self.assertEqual(len(chat_keys), 2)
                self.assertEqual(len(set(chat_keys)), 1)
                self.assertEqual(upload_tickets, 0)
                self.assertEqual(caught.exception.status, 400)
                self.assertTrue(caught.exception.maybe_accepted)
            finally:
                await close_shared_session()
                raw_server.close()
                await raw_server.wait_closed()

        for first_status, reason in (
            (504, "Gateway Timeout"),
            (502, "Bad Gateway"),
            (500, "Internal Server Error"),
            (408, "Request Timeout"),
        ):
            with self.subTest(first_status=first_status):
                await run_case(first_status, reason)


if __name__ == "__main__":
    unittest.main()
