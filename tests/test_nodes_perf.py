"""Tests for node performance improvements: bounded LRU cache, concurrent uploads, thread offload, video streaming."""

from __future__ import annotations

import asyncio
import gc
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import aiohttp  # noqa: F401
except ImportError:  # pragma: no cover
    aiohttp = None

if aiohttp is not None:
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

    class _FakeVideoFromFile:
        def __init__(self, path):
            self.path = path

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
    comfy_api_latest.InputImpl = types.SimpleNamespace(VideoFromFile=_FakeVideoFromFile)
    comfy_exec = types.ModuleType("comfy_execution")
    comfy_exec_utils = types.ModuleType("comfy_execution.graph_utils")
    comfy_exec_utils.ExecutionBlocker = _ExecutionBlocker
    media_stub = types.ModuleType("spicyapi_nodes.media")
    media_stub.decode_video = lambda blob: {"decoded_video": blob}
    media_stub.decode_video_file = lambda path: _FakeVideoFromFile(str(path))
    media_stub.cleanup_temp_file = lambda path: Path(path).unlink(missing_ok=True)
    media_stub.decode_images = lambda blobs: ({"decoded_images": blobs}, None)
    media_stub.decode_audio = lambda blob: {"waveform": blob, "sample_rate": 44100}
    media_stub.split_image_batch = lambda img: [img] if img is not None else []
    media_stub.encode_image = lambda img: (f"img-{img}".encode(), "image/png")
    media_stub.encode_video = lambda vid: (f"vid-{vid}".encode(), "video/mp4")
    media_stub.encode_audio = lambda aud: (f"aud-{aud}".encode(), "audio/wav")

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
class NodesPerformanceTest(unittest.IsolatedAsyncioTestCase):
    async def test_upload_cache_is_bounded_lru_and_evicts_oldest_or_expired(self):
        nodes = _install_comfy_stubs(self)
        uploads: list[bytes] = []

        class FakeClient:
            api_key = "sk-lru"

            async def upload(self, data: bytes, content_type: str) -> str:
                uploads.append(data)
                return f"spicy://f/{data.decode()}"

        client = FakeClient()
        with mock.patch.object(nodes, "UPLOAD_CACHE_MAX_ENTRIES", 3):
            await nodes._upload(client, b"a", "image/png")
            await nodes._upload(client, b"b", "image/png")
            await nodes._upload(client, b"c", "image/png")
            # Touch "a" so "b" becomes the least recently used entry.
            reused: set[tuple[str, str]] = set()
            self.assertEqual(await nodes._upload(client, b"a", "image/png", reused_cache=reused), "spicy://f/a")
            self.assertEqual(len(reused), 1)

            # Adding "d" must evict "b", keeping "c", "a", "d".
            await nodes._upload(client, b"d", "image/png")
            self.assertEqual(len(nodes._upload_cache), 3)
            self.assertEqual(len(uploads), 4)

            # "a" is still cached (no new upload), while "b" must upload again.
            await nodes._upload(client, b"a", "image/png")
            self.assertEqual(len(uploads), 4)
            await nodes._upload(client, b"b", "image/png")
            self.assertEqual(len(uploads), 5)

        # Expired entry is dropped on lookup and re-uploaded.
        first_key = next(iter(nodes._upload_cache))
        nodes._upload_cache[first_key] = ("spicy://f/stale", time.time() - nodes.UPLOAD_CACHE_SECONDS - 10)
        self.assertIsNone(nodes._cache_get_upload(first_key))
        self.assertNotIn(first_key, nodes._upload_cache)

    async def test_upload_cache_isolates_entries_by_base_url(self):
        nodes = _install_comfy_stubs(self)
        bytes_uploads: list[str] = []
        file_uploads: list[str] = []

        class ScopedClient:
            def __init__(self, api_key: str, base_url: str, label: str):
                self.api_key = api_key
                self.base_url = base_url
                self.label = label

            async def upload(self, data: bytes, content_type: str) -> str:
                bytes_uploads.append(self.label)
                return f"spicy://{self.label}/bytes"

            async def upload_file(self, path: str, content_type: str) -> str:
                file_uploads.append(self.label)
                return f"spicy://{self.label}/file"

        client_a = ScopedClient("sk-shared", "https://api-a.example", "a")
        client_a_slash = ScopedClient("sk-shared", "https://api-a.example/", "a-slash")
        client_b = ScopedClient("sk-shared", "https://api-b.example", "b")

        self.assertEqual(await nodes._upload(client_a, b"same", "image/png"), "spicy://a/bytes")
        # Same base_url (ignoring trailing slash) hits the cache.
        self.assertEqual(await nodes._upload(client_a_slash, b"same", "image/png"), "spicy://a/bytes")
        # Different base_url with the same API key must not reuse endpoint A's URI.
        self.assertEqual(await nodes._upload(client_b, b"same", "image/png"), "spicy://b/bytes")
        self.assertEqual(bytes_uploads, ["a", "b"])

        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"same-file-bytes")
            sample_path = Path(handle.name)
        self.addCleanup(lambda: sample_path.unlink(missing_ok=True))

        self.assertEqual(await nodes._upload_file(client_a, str(sample_path), "application/pdf"), "spicy://a/file")
        self.assertEqual(
            await nodes._upload_file(client_a_slash, str(sample_path), "application/pdf"), "spicy://a/file"
        )
        self.assertEqual(await nodes._upload_file(client_b, str(sample_path), "application/pdf"), "spicy://b/file")
        self.assertEqual(file_uploads, ["a", "b"])

    async def test_multi_image_and_chat_uploads_run_concurrently_bounded_and_preserve_order(self):
        nodes = _install_comfy_stubs(self)
        active = 0
        peak = 0
        main_thread = threading.current_thread()
        encode_threads: list[threading.Thread] = []

        def encode_image(img):
            encode_threads.append(threading.current_thread())
            return f"img-{img}".encode(), "image/png"

        class SlowClient:
            api_key = "sk-concurrent"

            async def upload(self, data: bytes, content_type: str) -> str:
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    # Earlier indices sleep longer so sequential vs concurrent order bugs surface immediately.
                    idx = int(data.decode().split("-")[1])
                    await asyncio.sleep(0.05 * (6 - idx))
                    return f"spicy://f/{idx}"
                finally:
                    active -= 1

        spec = FieldSpec(name="reference_image_urls", label="refs", kind="images", required=True)
        raw = {f"ref_{i}": i for i in range(6)}

        with (
            mock.patch.object(nodes, "UPLOAD_CONCURRENCY", 3),
            mock.patch.object(nodes.media, "encode_image", side_effect=encode_image),
        ):
            result = await nodes._field_value(SlowClient(), spec, raw)

        self.assertEqual(result, [f"spicy://f/{i}" for i in range(6)])
        self.assertGreater(peak, 1)
        self.assertLessEqual(peak, 3)
        self.assertTrue(all(t is not main_thread for t in encode_threads))

    async def test_local_file_field_uses_streaming_upload_file_and_caches_by_sha256(self):
        nodes = _install_comfy_stubs(self)
        upload_file_calls: list[tuple[str, str]] = []
        upload_bytes_calls: list[bytes] = []

        class StreamOnlyClient:
            api_key = "sk-file"

            async def upload(self, data: bytes, content_type: str) -> str:
                upload_bytes_calls.append(data)
                return "spicy://f/unexpected"

            async def upload_file(self, path: str, content_type: str) -> str:
                upload_file_calls.append((path, content_type))
                return "spicy://f/streamed_1"

        with tempfile.TemporaryDirectory() as input_dir:
            sample = Path(input_dir) / "doc.pdf"
            sample.write_bytes(b"%PDF-1.4\n" + b"body" * 1000)
            folder_paths_stub = types.ModuleType("folder_paths")
            folder_paths_stub.get_input_directory = lambda: input_dir

            spec = FieldSpec(name="document_url", label="document", kind="file", required=True)
            client = StreamOnlyClient()
            with mock.patch.dict(sys.modules, {"folder_paths": folder_paths_stub}):
                uri1 = await nodes._field_value(client, spec, "doc.pdf")
                reused: set[tuple[str, str]] = set()
                uri2 = await nodes._field_value(client, spec, "doc.pdf", reused_cache=reused)

        self.assertEqual(uri1, "spicy://f/streamed_1")
        self.assertEqual(uri2, "spicy://f/streamed_1")
        self.assertEqual(len(upload_file_calls), 1)
        self.assertEqual(upload_file_calls[0][1], "application/pdf")
        self.assertEqual(upload_bytes_calls, [])
        self.assertEqual(len(reused), 1)

    async def test_collect_outputs_offloads_decode_and_cleans_temp_video_on_failure(self):
        nodes = _install_comfy_stubs(self)
        main_thread = threading.current_thread()
        decode_threads: list[threading.Thread] = []

        def tracked_decode_images(blobs):
            decode_threads.append(threading.current_thread())
            return ("IMAGES", "ALPHA")

        def tracked_decode_video_file(path):
            decode_threads.append(threading.current_thread())
            return {"video_path": str(path)}

        with tempfile.TemporaryDirectory() as tmpdir:
            video_file = Path(tmpdir) / "clip.mp4"
            video_file.write_bytes(b"mp4-bytes")

            class FakeClient:
                async def download(self, url: str) -> bytes:
                    if url.endswith("fail.png"):
                        raise RuntimeError("frame download failed")
                    return b"img-bytes"

                async def download_to_file(self, url: str, **kwargs) -> Path:
                    return video_file

            with (
                mock.patch.object(nodes.media, "decode_images", side_effect=tracked_decode_images),
                mock.patch.object(nodes.media, "decode_video_file", side_effect=tracked_decode_video_file),
            ):
                # Image decode runs on a worker thread.
                img_out = await nodes._collect_outputs(
                    FakeClient(),
                    OutputPlan("image", alpha=True),
                    {"taskId": "t_img", "output": {"assets": [{"mime": "image/png", "url": "https://x/a.png"}]}},
                )
                self.assertEqual(img_out, ["IMAGES", "ALPHA", "t_img"])

                # Video output streams to file and cleans it up when last_frame download fails.
                with self.assertRaisesRegex(RuntimeError, "frame download failed"):
                    await nodes._collect_outputs(
                        FakeClient(),
                        OutputPlan("video", last_frame=True),
                        {
                            "taskId": "t_vid",
                            "output": {
                                "assets": [
                                    {"mime": "video/mp4", "url": "https://x/v.mp4"},
                                    {"mime": "image/png", "url": "https://x/fail.png"},
                                ]
                            },
                        },
                    )
                self.assertFalse(video_file.exists())

        self.assertEqual(len(decode_threads), 2)
        self.assertTrue(all(t is not main_thread for t in decode_threads))

    async def test_chat_node_uploads_multiple_images_concurrently_in_order(self):
        nodes = _install_comfy_stubs(self)
        active = 0
        peak = 0
        seen_body: dict = {}

        class SlowChatClient:
            def __init__(self, api_key, base_url, interrupt_check=None):
                self.api_key = api_key

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def upload(self, data: bytes, content_type: str) -> str:
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    idx = int(data.decode().split("-")[1])
                    await asyncio.sleep(0.04 * (5 - idx))
                    return f"spicy://f/chat_{idx}"
                finally:
                    active -= 1

            async def chat_completion(self, body, *, idempotency_key):
                seen_body.update(body)
                return {"choices": [{"message": {"content": "done"}}], "usage": {"total_tokens": 12}}

        chat_cls = nodes.make_chat_node([{"model": "acme/chat/v1"}])
        self.assertIsNotNone(chat_cls)
        with (
            mock.patch.object(nodes, "SpicyClient", SlowChatClient),
            mock.patch.object(nodes, "UPLOAD_CONCURRENCY", 2),
            mock.patch.object(nodes.config, "get_api_key", return_value=("sk-chat", "env")),
            mock.patch.object(nodes.config, "get_base_url", return_value="https://api.test"),
        ):
            out = await chat_cls.execute(
                model="acme/chat/v1",
                prompt="compare",
                system="",
                max_tokens=100,
                temperature=-1.0,
                seed=0,
                images={f"image_{i}": i for i in range(4)},
            )

        self.assertEqual(out.values, ("done",))
        self.assertGreater(peak, 1)
        self.assertLessEqual(peak, 2)
        parts = seen_body["messages"][0]["content"]
        self.assertEqual(
            [p["image_url"]["url"] for p in parts[1:]],
            [f"spicy://f/chat_{i}" for i in range(4)],
        )

    def test_media_decode_video_file_tracks_for_exit_cleanup_and_survives_gc_for_as_trimmed(self):
        class FakeVideoFromFile:
            def __init__(self, path: str, *, start: float = 0.0, duration: float | None = None):
                self.path = path
                self.start = start
                self.duration = duration

            def as_trimmed(self, start: float, duration: float) -> FakeVideoFromFile:
                # Matches ComfyUI's VideoFromFile.as_trimmed, which returns a new wrapper sharing
                # the same underlying on-disk file path.
                return FakeVideoFromFile(self.path, start=start, duration=duration)

            def read_bytes(self) -> bytes:
                return Path(self.path).read_bytes()

        comfy_api = types.ModuleType("comfy_api")
        comfy_api_latest = types.ModuleType("comfy_api.latest")
        comfy_api_latest.InputImpl = types.SimpleNamespace(VideoFromFile=FakeVideoFromFile)
        pil_mod = types.ModuleType("PIL")
        pil_mod.Image = types.SimpleNamespace()

        stubs = {
            "numpy": types.ModuleType("numpy"),
            "torch": types.ModuleType("torch"),
            "PIL": pil_mod,
            "comfy_api": comfy_api,
            "comfy_api.latest": comfy_api_latest,
        }
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
            handle.write(b"fake-mp4")
            path = Path(handle.name)
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        import spicyapi_nodes

        had_attr = hasattr(spicyapi_nodes, "media")
        prev_attr = getattr(spicyapi_nodes, "media", None)
        prev_mod = sys.modules.pop("spicyapi_nodes.media", None)
        if had_attr:
            delattr(spicyapi_nodes, "media")

        def restore_media():
            sys.modules.pop("spicyapi_nodes.media", None)
            if prev_mod is not None:
                sys.modules["spicyapi_nodes.media"] = prev_mod
            if had_attr:
                spicyapi_nodes.media = prev_attr
            elif hasattr(spicyapi_nodes, "media"):
                delattr(spicyapi_nodes, "media")

        self.addCleanup(restore_media)
        with mock.patch.dict(sys.modules, stubs):
            import spicyapi_nodes.media as real_media

            video = real_media.decode_video_file(path)
            self.assertEqual(video.path, str(path))
            self.assertIn(str(path), real_media._TEMP_VIDEO_PATHS)
            self.assertTrue(path.exists())

            trimmed = video.as_trimmed(1.0, 2.0)
            del video
            gc.collect()
            # Dropping the original VideoFromFile must not delete the file shared by as_trimmed.
            self.assertTrue(path.exists())
            self.assertEqual(trimmed.read_bytes(), b"fake-mp4")
            self.assertIn(str(path), real_media._TEMP_VIDEO_PATHS)

            # Process-exit cleanup removes the temporary file and clears the tracking set.
            real_media._cleanup_all_temp_videos()
            self.assertFalse(path.exists())
            self.assertNotIn(str(path), real_media._TEMP_VIDEO_PATHS)


if __name__ == "__main__":
    unittest.main()
