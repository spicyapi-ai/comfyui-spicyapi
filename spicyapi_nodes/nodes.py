"""ComfyUI node classes: one per media model, plus Chat and LoRA helpers."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from comfy_api.latest import io

from . import config, media
from .client import (
    SpicyApiError,
    SpicyClient,
    SpicyTaskFailed,
    SpicyWorkflowFailed,
    output_assets,
    output_text,
)
from .fields import (
    MODEL_DEFAULT,
    OMIT,
    OMIT_NUMBER,
    RERUN_SEED,
    RERUN_SEED_TOOLTIP,
    FieldSpec,
    OutputPlan,
    build_fields,
    category_for,
    model_page,
    needs_rerun_seed,
    node_id_for,
    plan_outputs,
    widget_to_value,
)
from .pricing import badge_for, describe_price, format_usd
from .workflows import (
    WORKFLOW_ASPECT_RATIOS,
    WORKFLOW_AUDIO_OPTIONS,
    WORKFLOW_PRESETS,
    WORKFLOW_RESOLUTIONS,
    build_workflow_input,
    first_asset_url,
    preset_media_kind,
    workflow_done_line,
    workflow_status_line,
)

log = logging.getLogger("spicyapi")

LORAS = io.Custom("SPICY_LORAS")

NO_KEY_MESSAGE = (
    "No SpicyAPI key is set. Open Settings > SpicyAPI and paste a key from "
    "https://spicyapi.ai/console/keys, or set the SPICY_API_KEY environment variable, then run "
    "the workflow again."
)
UPLOAD_CACHE_SECONDS = 12 * 3600
UPLOAD_CACHE_MAX_ENTRIES = 500
UPLOAD_CONCURRENCY = 4
# Fast, inexpensive and able to read images; the first one still in the catalogue is preselected.
CHAT_DEFAULTS = ("google/gemini-3.7-flash/chat", "google/gemini-3-flash-preview/chat", "deepseek/v4.1-flash/chat")
DEFAULT_TASK_TIMEOUT_SECONDS = 3600
_UPLOAD_FIELD_KINDS = frozenset({"image", "images", "video", "videos", "audio", "audios", "file"})

# Bounded LRU cache: (account scope hash, sha256) -> (spicy:// URI, uploaded at). Uploaded files
# are kept for a day, so re-running a workflow with a different prompt does not send the same
# picture again.
_upload_cache: OrderedDict[tuple[str, str], tuple[str, float]] = OrderedDict()


def _interrupt_check() -> None:
    import comfy.model_management

    comfy.model_management.throw_exception_if_processing_interrupted()


def _show(node_id: str | None, text: str) -> None:
    if not node_id:
        return
    try:
        from server import PromptServer

        PromptServer.instance.send_progress_text(text, node_id)
    except Exception:  # the status line is a courtesy; never fail a run over it
        pass


def _money(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _cache_get_upload(key: tuple[str, str]) -> str | None:
    cached = _upload_cache.get(key)
    if cached is None:
        return None
    uri, uploaded_at = cached
    if time.time() - uploaded_at >= UPLOAD_CACHE_SECONDS:
        _upload_cache.pop(key, None)
        return None
    _upload_cache.move_to_end(key)
    return uri


def _cache_put_upload(key: tuple[str, str], uri: str) -> None:
    _upload_cache[key] = (uri, time.time())
    _upload_cache.move_to_end(key)
    while len(_upload_cache) > UPLOAD_CACHE_MAX_ENTRIES:
        _upload_cache.popitem(last=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str, chunk_size: int = 256 * 1024) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _upload_account_scope(client: SpicyClient) -> str:
    base_url = str(getattr(client, "base_url", "") or "").rstrip("/")
    api_key = str(getattr(client, "api_key", "") or "")
    return hashlib.sha256(f"{base_url}\n{api_key}".encode()).hexdigest()[:16]


async def _upload(
    client: SpicyClient,
    data: bytes,
    content_type: str,
    *,
    reused_cache: set[tuple[str, str]] | None = None,
) -> str:
    account = _upload_account_scope(client)
    digest = await asyncio.to_thread(_sha256_bytes, data)
    key = (account, digest)
    cached = _cache_get_upload(key)
    if cached is not None:
        if reused_cache is not None:
            reused_cache.add(key)
        return cached
    uri = await client.upload(data, content_type)
    _cache_put_upload(key, uri)
    return uri


async def _upload_file(
    client: SpicyClient,
    path: str,
    content_type: str,
    *,
    reused_cache: set[tuple[str, str]] | None = None,
) -> str:
    account = _upload_account_scope(client)
    digest = await asyncio.to_thread(_sha256_file, path)
    key = (account, digest)
    cached = _cache_get_upload(key)
    if cached is not None:
        if reused_cache is not None:
            reused_cache.add(key)
        return cached
    uri = await client.upload_file(path, content_type)
    _cache_put_upload(key, uri)
    return uri


async def _encode_and_upload(
    client: SpicyClient,
    encoder: Callable[[Any], tuple[bytes, str]],
    item: Any,
    *,
    reused_cache: set[tuple[str, str]] | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> str:
    async def run() -> str:
        data, content_type = await asyncio.to_thread(encoder, item)
        return await _upload(client, data, content_type, reused_cache=reused_cache)

    if semaphore is None:
        return await run()
    async with semaphore:
        return await run()


def _is_stale_upload_error(error: SpicyApiError) -> bool:
    """True when a plain HTTP 400 may mean a cached ``spicy://`` upload expired or was purged after use.

    SpicyAPI localises error messages to the account's API error language, so we never branch on the
    message text. Specific business codes such as 40004 (unsupported parameter combination) are left
    alone. Errors from an attempt that may already have been accepted are never re-submitted under
    a fresh idempotency key.
    """
    if getattr(error, "maybe_accepted", False):
        return False
    return error.status == 400 and error.code in (None, 400)


def _evict_cached_uploads(keys: set[tuple[str, str]]) -> bool:
    removed = False
    for key in keys:
        if _upload_cache.pop(key, None) is not None:
            removed = True
    return removed


def _content_type_for_path(path: str) -> str:
    guessed, _ = mimetypes.guess_type(path)
    suffix = os.path.splitext(path)[1].lower()
    overrides = {
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".key": "application/vnd.apple.keynote",
        ".pages": "application/vnd.apple.pages",
        ".numbers": "application/vnd.apple.numbers",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
    }
    return overrides.get(suffix) or guessed or "application/octet-stream"


def _input_file(name: str) -> str:
    """Resolve a file name inside ComfyUI's input folder, and nowhere else.

    Workflows are shared freely, so a path typed into a node must not be able to reach outside
    the folder meant for inputs (a workflow pointing at ~/.ssh would otherwise upload it).
    """
    import folder_paths

    base = os.path.realpath(folder_paths.get_input_directory())
    candidate = os.path.realpath(os.path.join(base, name))
    if os.path.commonpath([base, candidate]) != base:
        raise ValueError(
            f"{name} is outside ComfyUI's input folder. Put the file in {base} and give its name, "
            "or use an https:// link."
        )
    if not os.path.isfile(candidate):
        raise ValueError(f"{name} was not found in ComfyUI's input folder ({base}).")
    return candidate


def _socket_values(value: Any) -> list[Any]:
    """Values connected to an Autogrow group, in socket order."""
    if value is None:
        return []
    if isinstance(value, dict):

        def index(key: str) -> int:
            match = re.search(r"(\d+)$", key)
            return int(match.group(1)) if match else 0

        return [value[k] for k in sorted(value, key=index) if value[k] is not None]
    return [value]


async def _field_value(
    client: SpicyClient,
    spec: FieldSpec,
    raw: Any,
    *,
    reused_cache: set[tuple[str, str]] | None = None,
    upload_semaphore: asyncio.Semaphore | None = None,
) -> Any:
    sem = upload_semaphore or asyncio.Semaphore(UPLOAD_CONCURRENCY)
    if spec.kind == "image":
        pictures = media.split_image_batch(raw)
        if not pictures:
            return OMIT
        if len(pictures) > 1:
            log.info("SpicyAPI: '%s' takes one image; using the first of %d", spec.label, len(pictures))
        return await _encode_and_upload(
            client, media.encode_image, pictures[0], reused_cache=reused_cache, semaphore=sem
        )
    if spec.kind == "images":
        pictures = [p for value in _socket_values(raw) for p in media.split_image_batch(value)]
        if not pictures:
            return OMIT
        return list(
            await asyncio.gather(
                *(
                    _encode_and_upload(client, media.encode_image, p, reused_cache=reused_cache, semaphore=sem)
                    for p in pictures
                )
            )
        )
    if spec.kind == "video":
        if raw is None:
            return OMIT
        return await _encode_and_upload(client, media.encode_video, raw, reused_cache=reused_cache, semaphore=sem)
    if spec.kind == "videos":
        clips = _socket_values(raw)
        if not clips:
            return OMIT
        return list(
            await asyncio.gather(
                *(
                    _encode_and_upload(client, media.encode_video, c, reused_cache=reused_cache, semaphore=sem)
                    for c in clips
                )
            )
        )
    if spec.kind == "audio":
        if raw is None:
            return OMIT
        return await _encode_and_upload(client, media.encode_audio, raw, reused_cache=reused_cache, semaphore=sem)
    if spec.kind == "audios":
        clips = _socket_values(raw)
        if not clips:
            return OMIT
        return list(
            await asyncio.gather(
                *(
                    _encode_and_upload(client, media.encode_audio, c, reused_cache=reused_cache, semaphore=sem)
                    for c in clips
                )
            )
        )
    if spec.kind == "loras":
        return list(raw) if raw else OMIT
    if spec.kind == "file":
        text = str(raw or "").strip()
        if not text:
            return OMIT
        if text.startswith(("http://", "https://", "spicy://")):
            return text
        async with sem:
            path = await asyncio.to_thread(_input_file, text)
            return await _upload_file(client, path, _content_type_for_path(path), reused_cache=reused_cache)
    value = widget_to_value(spec, raw)
    if value is not OMIT and spec.kind == "string" and spec.required and not str(value).strip():
        raise ValueError(f"'{spec.label}' is required")
    return value


def _input_for(spec: FieldSpec) -> io.Input:
    common = {"tooltip": spec.tooltip or None}
    optional = not spec.required
    label = spec.label if spec.label != spec.name else None
    if spec.kind in ("image", "video", "audio"):
        socket = {"image": io.Image, "video": io.Video, "audio": io.Audio}[spec.kind]
        return socket.Input(spec.name, display_name=label, optional=optional, **common)
    if spec.kind in ("images", "videos", "audios"):
        socket = {"images": io.Image, "videos": io.Video, "audios": io.Audio}[spec.kind]
        # Sockets are named after the field (reference_image_0, reference_image_1...), since the
        # group label itself is not drawn on the node.
        stem = re.sub(r"_urls?$", "", spec.name)
        prefix = f"{stem}_"
        return io.Autogrow.Input(
            spec.name,
            template=io.Autogrow.TemplatePrefix(
                socket.Input(stem, optional=spec.min_items == 0),
                prefix=prefix,
                min=spec.min_items,
                max=spec.max_items,
            ),
            display_name=label,
            optional=optional,
            **common,
        )
    if spec.kind == "loras":
        return LORAS.Input(spec.name, display_name=label, optional=True, **common)
    if spec.kind in ("int_socket", "float_socket"):
        number = io.Int if spec.kind == "int_socket" else io.Float
        return number.Input(spec.name, display_name=label, optional=True, force_input=True, **common)
    widget = {"advanced": spec.advanced or None, "display_name": label, **common}
    if spec.kind == "combo":
        return io.Combo.Input(spec.name, options=spec.options, default=spec.default, **widget)
    if spec.kind == "bool":
        return io.Boolean.Input(spec.name, default=bool(spec.default), **widget)
    if spec.kind == "int":
        extra: dict[str, Any] = {}
        if spec.seed:
            # Fixed, not randomize: every run is billed, so queueing the same workflow twice
            # should reuse the cached result instead of paying for a second one by surprise.
            extra["control_after_generate"] = io.ControlAfterGenerate.fixed
        if spec.slider:
            extra["display_mode"] = io.NumberDisplay.slider
        return io.Int.Input(
            spec.name,
            default=int(spec.default),
            min=int(spec.minimum) if spec.minimum is not None else -(2**31),
            max=int(spec.maximum) if spec.maximum is not None else 2**31 - 1,
            step=int(spec.step or 1),
            **extra,
            **widget,
        )
    if spec.kind == "float":
        extra = {"display_mode": io.NumberDisplay.slider} if spec.slider else {}
        step = float(spec.step or 0.01)
        return io.Float.Input(
            spec.name,
            default=float(spec.default),
            min=float(spec.minimum) if spec.minimum is not None else -1e9,
            max=float(spec.maximum) if spec.maximum is not None else 1e9,
            step=step,
            round=step,
            **extra,
            **widget,
        )
    if spec.kind in ("string", "file", "json"):
        placeholder = "File name in ComfyUI/input, or an https:// link" if spec.kind == "file" else None
        return io.String.Input(
            spec.name,
            default=str(spec.default or ""),
            multiline=spec.multiline,
            placeholder=placeholder,
            **widget,
        )
    raise ValueError(f"unhandled field kind {spec.kind}")


def _outputs_for(plan: OutputPlan) -> list[io.Output]:
    task_id = io.String.Output(
        "task_id", display_name="task id", tooltip="The SpicyAPI task id, for the console logs or support."
    )
    if plan.primary == "image":
        outputs: list[io.Output] = [io.Image.Output("images", display_name="images")]
        if plan.alpha:
            outputs.append(
                io.Mask.Output("alpha", display_name="alpha", tooltip="Transparency of each image: 1 is opaque.")
            )
        return [*outputs, task_id]
    if plan.primary == "video":
        outputs = [io.Video.Output("video", display_name="video")]
        if plan.last_frame:
            outputs.append(
                io.Image.Output("last_frame", display_name="last frame", tooltip="Needs return_last_frame turned on.")
            )
        return [*outputs, task_id]
    if plan.primary == "audio":
        return [
            io.Audio.Output(
                "audio",
                display_name="audio",
                tooltip="Several results come back as a batch; Save Audio writes one file each.",
            ),
            task_id,
        ]
    if plan.primary == "text":
        return [io.String.Output("text", display_name="text"), task_id]
    return [
        io.Image.Output("previews", display_name="previews"),
        io.String.Output("text", display_name="text"),
        task_id,
    ]


def _download_temp_dir() -> Path | None:
    try:
        import folder_paths

        return Path(folder_paths.get_temp_directory()) / "spicyapi-downloads"
    except Exception:
        return None


def _suffix_for_mime(mime: Any, default: str = "") -> str:
    text = str(mime or "").split(";", 1)[0].strip().lower()
    overrides = {
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/quicktime": ".mov",
        "audio/mpeg": ".mp3",
        "audio/wav": ".wav",
    }
    if text in overrides:
        return overrides[text]
    guessed = mimetypes.guess_extension(text) if text else None
    return guessed or default


def _cleanup_video_file(path: Path | str | None) -> None:
    if path is None:
        return
    cleanup = getattr(media, "cleanup_temp_file", None)
    if callable(cleanup):
        cleanup(path)
    else:
        with contextlib.suppress(OSError):
            os.unlink(path)


async def _download_all(
    client: SpicyClient, assets: list[dict[str, Any]], prefix: str, limit: int | None = None
) -> list[bytes]:
    wanted = [a for a in assets if str(a.get("mime") or "").startswith(prefix) and a.get("url")]
    if limit is not None:
        wanted = wanted[:limit]
    return list(await asyncio.gather(*(client.download(str(a["url"])) for a in wanted)))


async def _collect_outputs(client: SpicyClient, plan: OutputPlan, task: dict[str, Any]) -> list[Any]:
    from comfy_execution.graph_utils import ExecutionBlocker

    task_id = str(task.get("taskId") or "")
    assets = output_assets(task)
    if plan.primary == "image":
        blobs = await _download_all(client, assets, "image/")
        images, alpha = await asyncio.to_thread(media.decode_images, blobs)
        return [images, alpha, task_id] if plan.alpha else [images, task_id]
    if plan.primary == "video":
        video_asset = next((a for a in assets if str(a.get("mime") or "").startswith("video/") and a.get("url")), None)
        if video_asset is None:
            raise ValueError(f"task {task_id} finished without a video")
        stream_to_disk = callable(getattr(client, "download_to_file", None)) and callable(
            getattr(media, "decode_video_file", None)
        )
        video_path: Path | None = None
        try:
            if stream_to_disk:
                video_path = await client.download_to_file(
                    str(video_asset["url"]),
                    directory=_download_temp_dir(),
                    suffix=_suffix_for_mime(video_asset.get("mime"), ".mp4"),
                )
                video_out = await asyncio.to_thread(media.decode_video_file, video_path)
            else:
                video_blob = await client.download(str(video_asset["url"]))
                video_out = await asyncio.to_thread(media.decode_video, video_blob)
            result: list[Any] = [video_out]
            if plan.last_frame:
                frames = await _download_all(client, assets, "image/", limit=1)
                result.append(
                    (await asyncio.to_thread(media.decode_images, frames))[0]
                    if frames
                    else ExecutionBlocker("Turn on return_last_frame on the SpicyAPI node to get the last frame.")
                )
            return [*result, task_id]
        except BaseException:
            _cleanup_video_file(video_path)
            raise
    if plan.primary == "audio":
        blobs = await _download_all(client, assets, "audio/")
        clips = list(await asyncio.gather(*(asyncio.to_thread(media.decode_audio, blob) for blob in blobs)))
        if not clips:
            raise ValueError(f"task {task_id} finished without audio")
        batch = await asyncio.to_thread(_audio_batch, clips)
        return [batch, task_id]
    if plan.primary == "text":
        return [_task_text(task), task_id]
    blobs = await _download_all(client, assets, "image/")
    previews = (await asyncio.to_thread(media.decode_images, blobs))[0] if blobs else media.empty_image()
    return [previews, _task_text(task), task_id]


def _task_text(task: dict[str, Any]) -> str:
    text = output_text(task)
    if text is not None:
        return text
    output = task.get("output")
    if isinstance(output, dict):
        rest = {k: v for k, v in output.items() if k != "assets"}
        if rest:
            return json.dumps(rest, ensure_ascii=False, indent=2)
    return ""


def _audio_batch(clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Several clips as one AUDIO batch, padded to the longest and matched on sample rate."""
    import torch

    rate = clips[0]["sample_rate"]
    channels = max(c["waveform"].shape[1] for c in clips)
    waves = []
    for clip in clips:
        wave = clip["waveform"][0]
        if clip["sample_rate"] != rate:
            length = round(wave.shape[1] * rate / clip["sample_rate"])
            wave = torch.nn.functional.interpolate(wave.unsqueeze(0), size=length, mode="linear", align_corners=False)[
                0
            ]
        if wave.shape[0] < channels:
            wave = wave.repeat(channels // wave.shape[0], 1)[:channels]
        waves.append(wave)
    length = max(w.shape[1] for w in waves)
    padded = [torch.nn.functional.pad(w, (0, length - w.shape[1])) for w in waves]
    return {"waveform": torch.stack(padded), "sample_rate": rate}


async def _quote_within_limit(client: SpicyClient, model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Quote the run and stop, before anything is charged, if it could exceed the user's limit."""
    quote = await client.quote(model_id, payload)
    ceiling = config.get_max_cost_per_run()
    worst = _money(quote.get("maxCharge")) or _money(quote.get("estimatedCost"))
    if ceiling is not None and worst is not None and worst > ceiling:
        raise ValueError(
            f"This run could cost up to {format_usd(worst)}, above your limit of "
            f"{format_usd(ceiling)} per run (Settings > SpicyAPI). Nothing was charged."
        )
    return quote


async def run_model(
    model: dict[str, Any],
    specs: list[FieldSpec],
    plan: OutputPlan,
    node_id: str | None,
    values: dict[str, Any],
) -> list[Any]:
    api_key, _ = config.get_api_key()
    if not api_key:
        raise ValueError(NO_KEY_MESSAGE)
    model_id = str(model["model"])
    started = time.monotonic()
    async with SpicyClient(api_key, config.get_base_url(), interrupt_check=_interrupt_check) as client:
        _show(node_id, "Preparing inputs...")

        async def build_payload(reused: set[tuple[str, str]]) -> dict[str, Any]:
            # Validate cheap scalar/JSON fields before issuing any media uploads.
            resolved: dict[str, Any] = {}
            upload_specs: list[FieldSpec] = []
            for spec in specs:
                if spec.kind in _UPLOAD_FIELD_KINDS:
                    upload_specs.append(spec)
                else:
                    value = await _field_value(client, spec, values.get(spec.name), reused_cache=reused)
                    if value is not OMIT:
                        resolved[spec.name] = value
            if upload_specs:
                sem = asyncio.Semaphore(UPLOAD_CONCURRENCY)
                uploaded = await asyncio.gather(
                    *(
                        _field_value(
                            client,
                            spec,
                            values.get(spec.name),
                            reused_cache=reused,
                            upload_semaphore=sem,
                        )
                        for spec in upload_specs
                    )
                )
                for idx, spec in enumerate(upload_specs):
                    value = uploaded[idx]
                    if value is not OMIT:
                        resolved[spec.name] = value
            return {spec.name: resolved[spec.name] for spec in specs if spec.name in resolved}

        reused_cache: set[tuple[str, str]] = set()
        payload = await build_payload(reused_cache)

        try:
            quote = await _quote_within_limit(client, model_id, payload)
        except SpicyApiError as error:
            if not (_is_stale_upload_error(error) and _evict_cached_uploads(reused_cache)):
                raise
            log.info("SpicyAPI: cached reference upload rejected during quote; re-uploading inputs once")
            _show(node_id, "Re-uploading inputs...")
            reused_cache = set()
            payload = await build_payload(reused_cache)
            quote = await _quote_within_limit(client, model_id, payload)

        estimated = str(quote.get("estimatedCost") or "")
        _show(node_id, f"Submitting. Estimated {format_usd(estimated)}")

        idempotency_key = str(uuid.uuid4())
        try:
            task = await client.create_task(
                model_id,
                payload,
                idempotency_key=idempotency_key,
                quote_id=quote.get("quoteId"),
                expected_cost=estimated or None,
            )
        except SpicyApiError as error:
            if error.code == 40901:
                # The price moved between quote and submit: quote again and resend under the same
                # key, so a task the server did accept is recovered rather than created twice.
                quote = await _quote_within_limit(client, model_id, payload)
                estimated = str(quote.get("estimatedCost") or "")
                task = await client.create_task(
                    model_id,
                    payload,
                    idempotency_key=idempotency_key,
                    quote_id=quote.get("quoteId"),
                    expected_cost=estimated or None,
                )
            elif _is_stale_upload_error(error) and _evict_cached_uploads(reused_cache):
                log.info("SpicyAPI: cached reference upload rejected during submit; re-uploading inputs once")
                _show(node_id, "Re-uploading inputs...")
                payload = await build_payload(set())
                quote = await _quote_within_limit(client, model_id, payload)
                estimated = str(quote.get("estimatedCost") or "")
                _show(node_id, f"Submitting. Estimated {format_usd(estimated)}")
                task = await client.create_task(
                    model_id,
                    payload,
                    idempotency_key=str(uuid.uuid4()),
                    quote_id=quote.get("quoteId"),
                    expected_cost=estimated or None,
                )
            else:
                raise
        task_id = str(task.get("taskId") or "")

        def on_poll(record: dict[str, Any], elapsed: float) -> None:
            state = str(record.get("state") or "")
            label = {"queued": "Queued", "running": "Generating"}.get(state, state.capitalize())
            _show(node_id, f"{label} {int(elapsed)}s. Estimated {format_usd(estimated)}\nTask {task_id}")

        timeout = float(model.get("taskTimeoutSeconds") or DEFAULT_TASK_TIMEOUT_SECONDS) + 300
        try:
            final = await client.wait_for_task(task_id, timeout_seconds=timeout, on_poll=on_poll)
        except BaseException as error:
            if type(error).__name__ == "InterruptProcessingException":
                log.warning(
                    "SpicyAPI: stopped waiting for task %s. It keeps running on SpicyAPI and is "
                    "charged if it succeeds; its result stays available in the console logs.",
                    task_id,
                )
                _show(node_id, f"Stopped waiting. Task {task_id} keeps running on SpicyAPI.")
            raise
        if final.get("state") != "succeeded":
            _show(node_id, f"Failed: {final.get('errorCode') or final.get('state')}\nTask {task_id}")
            raise SpicyTaskFailed(final)

        _show(node_id, "Downloading result...")
        outputs = await _collect_outputs(client, plan, final)
        cost = final.get("cost")
        verb = "Charged" if final.get("settled") else "Held"
        _show(
            node_id,
            f"Done in {int(time.monotonic() - started)}s. {verb} {format_usd(cost)}\nTask {task_id}",
        )
        return outputs


def _inputs_for(specs: list[FieldSpec]) -> list[Any]:
    inputs = [_input_for(spec) for spec in specs]
    if needs_rerun_seed(specs):
        inputs.append(
            io.Int.Input(
                RERUN_SEED,
                default=0,
                min=0,
                max=2**31 - 1,
                # Fixed for the same reason as a real seed: queueing twice must not bill twice.
                control_after_generate=io.ControlAfterGenerate.fixed,
                tooltip=RERUN_SEED_TOOLTIP,
            )
        )
    return inputs


def make_model_node(model: dict[str, Any]) -> type[io.ComfyNode]:
    specs = build_fields(model.get("inputSchema") or {})
    plan = plan_outputs(model)
    node_id = node_id_for(str(model["model"]))
    badge = badge_for(model)
    description = "\n\n".join(
        part
        for part in (
            str(model.get("summary") or "").strip(),
            describe_price(badge),
            f"Model: {model['model']}",
            f"Docs and examples: {model_page(model)}" if model.get("familyPageSlug") else "",
        )
        if part
    )
    aliases = [str(model["model"]), "spicyapi"]
    family = model.get("familyDisplayName")
    if family:
        aliases.append(str(family))

    def define_schema(cls: type[io.ComfyNode]) -> io.Schema:
        return io.Schema(
            node_id=node_id,
            display_name=str(model.get("displayName") or model["model"]),
            category=category_for(model),
            description=description,
            inputs=_inputs_for(specs),
            outputs=_outputs_for(plan),
            hidden=[io.Hidden.unique_id],
            search_aliases=aliases,
        )

    async def execute(cls: type[io.ComfyNode], **kwargs: Any) -> io.NodeOutput:
        unique_id = cls.hidden.unique_id if cls.hidden is not None else None
        if needs_rerun_seed(specs):
            kwargs.pop(RERUN_SEED, None)
        outputs = await run_model(model, specs, plan, unique_id, kwargs)
        return io.NodeOutput(*outputs)

    return type(
        node_id,
        (io.ComfyNode,),
        {"define_schema": classmethod(define_schema), "execute": classmethod(execute)},
    )


# -- Managed Workflows -----------------------------------------------------


async def run_workflow_preset(
    *,
    preset: str,
    prompt: str,
    image: Any = None,
    video: Any = None,
    media_url: str = "",
    edit_prompt: str = "",
    video_prompt: str = "",
    aspect_ratio: str = MODEL_DEFAULT,
    resolution: str = MODEL_DEFAULT,
    duration_seconds: int = OMIT_NUMBER,
    generate_audio: str = MODEL_DEFAULT,
    extra_options_json: str = "",
    node_id: str | None = None,
) -> list[Any]:
    from comfy_execution.graph_utils import ExecutionBlocker

    api_key, _ = config.get_api_key()
    if not api_key:
        raise ValueError(NO_KEY_MESSAGE)

    started = time.monotonic()
    expected_media = preset_media_kind(preset)
    async with SpicyClient(api_key, config.get_base_url(), interrupt_check=_interrupt_check) as client:
        _show(node_id, f"Preparing {preset}...")

        async def build_payload(reused: set[tuple[str, str]]) -> dict[str, Any]:
            resolved_media_url = str(media_url or "").strip()
            if expected_media == "image" and image is not None:
                pictures = media.split_image_batch(image)
                if pictures:
                    if len(pictures) > 1:
                        log.info(
                            "SpicyAPI: workflow '%s' takes one image; using the first of %d", preset, len(pictures)
                        )
                    resolved_media_url = await _encode_and_upload(
                        client, media.encode_image, pictures[0], reused_cache=reused
                    )
            elif expected_media == "video" and video is not None:
                resolved_media_url = await _encode_and_upload(client, media.encode_video, video, reused_cache=reused)

            return build_workflow_input(
                preset,
                prompt=prompt,
                media_url=resolved_media_url,
                edit_prompt=edit_prompt,
                video_prompt=video_prompt,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                duration_seconds=duration_seconds,
                generate_audio=generate_audio,
                extra_options_json=extra_options_json,
            )

        reused_cache: set[tuple[str, str]] = set()
        payload = await build_payload(reused_cache)

        _show(node_id, f"Starting {preset}...")
        try:
            created = await client.run_workflow(preset, payload, idempotency_key=str(uuid.uuid4()))
        except SpicyApiError as error:
            if not (_is_stale_upload_error(error) and _evict_cached_uploads(reused_cache)):
                raise
            log.info("SpicyAPI: cached workflow upload rejected; re-uploading input once")
            _show(node_id, "Re-uploading inputs...")
            payload = await build_payload(set())
            _show(node_id, f"Starting {preset}...")
            created = await client.run_workflow(preset, payload, idempotency_key=str(uuid.uuid4()))
        workflow_id = str(created.get("workflowId") or "")
        if not workflow_id:
            raise SpicyApiError("workflow run started without returning a workflowId")

        def on_poll(record: dict[str, Any], elapsed: float) -> None:
            _show(node_id, workflow_status_line(record, elapsed))

        timeout = float(DEFAULT_TASK_TIMEOUT_SECONDS * 2)
        try:
            final = await client.wait_for_workflow(workflow_id, timeout_seconds=timeout, on_poll=on_poll)
        except BaseException as error:
            if type(error).__name__ == "InterruptProcessingException":
                log.warning(
                    "SpicyAPI: stopped waiting for workflow %s. Its current step keeps running on "
                    "SpicyAPI; check progress in the console under Logs.",
                    workflow_id,
                )
                _show(node_id, f"Stopped waiting. Workflow {workflow_id} may still be running.")
            raise

        if final.get("state") != "succeeded":
            _show(node_id, f"Failed: {final.get('errorCode') or final.get('state')}\nWorkflow {workflow_id}")
            raise SpicyWorkflowFailed(final)

        _show(node_id, "Downloading workflow result...")
        assets = output_assets(final)
        video_asset = next((a for a in assets if str(a.get("mime") or "").startswith("video/") and a.get("url")), None)
        image_assets = [a for a in assets if str(a.get("mime") or "").startswith("image/") and a.get("url")]

        video_path: Path | None = None
        try:
            if video_asset is not None:
                stream_to_disk = callable(getattr(client, "download_to_file", None)) and callable(
                    getattr(media, "decode_video_file", None)
                )
                if stream_to_disk:
                    video_coro = client.download_to_file(
                        str(video_asset["url"]),
                        directory=_download_temp_dir(),
                        suffix=_suffix_for_mime(video_asset.get("mime"), ".mp4"),
                    )
                    if image_assets:
                        video_path, image_blobs = await asyncio.gather(
                            video_coro,
                            _download_all(client, image_assets, "image/"),
                        )
                    else:
                        video_path = await video_coro
                        image_blobs = []
                    video_out: Any = await asyncio.to_thread(media.decode_video_file, video_path)
                else:
                    if image_assets:
                        video_blob, image_blobs = await asyncio.gather(
                            client.download(str(video_asset["url"])),
                            _download_all(client, image_assets, "image/"),
                        )
                    else:
                        video_blob = await client.download(str(video_asset["url"]))
                        image_blobs = []
                    video_out = await asyncio.to_thread(media.decode_video, video_blob)
                images_out: Any = (
                    (await asyncio.to_thread(media.decode_images, image_blobs))[0]
                    if image_blobs
                    else ExecutionBlocker("This workflow preset returned a video; connect the video output.")
                )
            elif image_assets:
                image_blobs = await _download_all(client, image_assets, "image/")
                images_out = (await asyncio.to_thread(media.decode_images, image_blobs))[0]
                video_out = ExecutionBlocker("This workflow preset returned an image; connect the images output.")
            else:
                raise ValueError(f"workflow {workflow_id} finished without downloadable image or video output")
        except BaseException:
            _cleanup_video_file(video_path)
            raise

        deliverable_url = first_asset_url(final)
        summary_json = json.dumps(final, ensure_ascii=False, indent=2)
        _show(node_id, workflow_done_line(final, time.monotonic() - started))
        return [video_out, images_out, deliverable_url, workflow_id, summary_json]


class SpicyAPIWorkflowRun(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SpicyAPIWorkflowRun",
            display_name="SpicyAPI Workflow Run",
            category="SpicyAPI/Workflows",
            description=(
                "Run an official SpicyAPI managed multi-step workflow preset (image-to-video-hd, "
                "image-to-4k-upscale, or video-extend-hd) and poll until the final media is ready. "
                "Billed step by step at each model's published rate; unexecuted steps are never charged."
            ),
            inputs=[
                io.Combo.Input(
                    "preset",
                    options=list(WORKFLOW_PRESETS),
                    default=WORKFLOW_PRESETS[0],
                    tooltip="Managed preset pipeline to execute on SpicyAPI.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Primary prompt applied to the workflow steps.",
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip="Source image for image-to-video-hd or image-to-4k-upscale.",
                ),
                io.Video.Input(
                    "video",
                    optional=True,
                    tooltip="Source video for video-extend-hd.",
                ),
                io.String.Input(
                    "media_url",
                    default="",
                    placeholder="Optional https:// or spicy:// URL when no image/video is connected",
                    tooltip="Optional source image or video URL used when the matching socket is not connected.",
                    advanced=True,
                ),
                io.String.Input(
                    "edit_prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional image editing prompt override for image-to-video-hd.",
                    advanced=True,
                ),
                io.String.Input(
                    "video_prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional motion prompt override for image-to-video-hd.",
                    advanced=True,
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(WORKFLOW_ASPECT_RATIOS),
                    default=MODEL_DEFAULT,
                    tooltip="Optional aspect ratio (image-to-video-hd, image-to-4k-upscale).",
                    advanced=True,
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(WORKFLOW_RESOLUTIONS),
                    default=MODEL_DEFAULT,
                    tooltip=(
                        "Target output resolution (720p/1080p for image-to-video-hd; 2k/4k/8k for "
                        "image-to-4k-upscale; 720p/1080p/2k/4k for video-extend-hd)."
                    ),
                    advanced=True,
                ),
                io.Int.Input(
                    "duration_seconds",
                    default=OMIT_NUMBER,
                    min=OMIT_NUMBER,
                    max=30,
                    step=1,
                    tooltip=(
                        "Video duration in seconds (3-15 for image-to-video-hd, 4-30 for "
                        "video-extend-hd). -1 uses the preset default."
                    ),
                    advanced=True,
                ),
                io.Combo.Input(
                    "generate_audio",
                    options=list(WORKFLOW_AUDIO_OPTIONS),
                    default=MODEL_DEFAULT,
                    tooltip="Optional audio generation toggle (image-to-video-hd, video-extend-hd).",
                    advanced=True,
                ),
                io.String.Input(
                    "extra_options_json",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Optional JSON object for preset-specific fields such as output_format "
                        "(image-to-4k-upscale) or extend_resolution (video-extend-hd)."
                    ),
                    advanced=True,
                ),
                io.Int.Input(
                    RERUN_SEED,
                    default=0,
                    min=0,
                    max=2**31 - 1,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    tooltip=(
                        "Not sent to the workflow API. Change this value (or switch control after "
                        "generate to randomize) to run the workflow again; every run is billed."
                    ),
                ),
            ],
            outputs=[
                io.Video.Output("video", display_name="video"),
                io.Image.Output("images", display_name="images"),
                io.String.Output("media_url", display_name="media url"),
                io.String.Output("workflow_id", display_name="workflow id"),
                io.String.Output("result_json", display_name="result json"),
            ],
            hidden=[io.Hidden.unique_id],
            search_aliases=[
                "workflow",
                "managed workflow",
                "pipeline",
                "spicyapi workflow",
                "image-to-video-hd",
                "image-to-4k-upscale",
                "video-extend-hd",
            ],
        )

    @classmethod
    async def execute(
        cls,
        preset: str,
        prompt: str,
        media_url: str = "",
        edit_prompt: str = "",
        video_prompt: str = "",
        aspect_ratio: str = MODEL_DEFAULT,
        resolution: str = MODEL_DEFAULT,
        duration_seconds: int = OMIT_NUMBER,
        generate_audio: str = MODEL_DEFAULT,
        extra_options_json: str = "",
        seed: int = 0,
        image: Any = None,
        video: Any = None,
    ) -> io.NodeOutput:
        _ = seed
        unique_id = cls.hidden.unique_id if cls.hidden is not None else None
        outputs = await run_workflow_preset(
            preset=preset,
            prompt=prompt,
            image=image,
            video=video,
            media_url=media_url,
            edit_prompt=edit_prompt,
            video_prompt=video_prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            duration_seconds=duration_seconds,
            generate_audio=generate_audio,
            extra_options_json=extra_options_json,
            node_id=unique_id,
        )
        return io.NodeOutput(*outputs)


# -- LoRA ------------------------------------------------------------------


class SpicyLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SpicyAPI_LoRA",
            display_name="SpicyAPI LoRA",
            category="SpicyAPI/Utils",
            description=(
                "Adds a LoRA weights file to a SpicyAPI LoRA model. Chain several of these to "
                "stack LoRAs; each model accepts up to three."
            ),
            inputs=[
                io.String.Input(
                    "url",
                    default="",
                    placeholder="https://.../weights.safetensors",
                    tooltip="Direct download URL of a .safetensors LoRA file. It must open without a login.",
                ),
                io.Float.Input(
                    "scale",
                    default=1.0,
                    min=0.0,
                    max=4.0,
                    step=0.05,
                    round=0.01,
                    tooltip="Strength of this LoRA, 0 to 4.",
                ),
                LORAS.Input("loras", optional=True, tooltip="LoRAs from another SpicyAPI LoRA node."),
            ],
            outputs=[LORAS.Output("loras", display_name="loras")],
            search_aliases=["lora", "spicyapi lora"],
        )

    @classmethod
    def execute(cls, url: str, scale: float, loras: list[dict[str, Any]] | None = None) -> io.NodeOutput:
        stack = list(loras or [])
        link = url.strip()
        if link:
            if not link.startswith(("http://", "https://")):
                raise ValueError("The LoRA url must be an http(s) link to the weights file.")
            stack.append({"path": link, "scale": round(float(scale), 4)})
        return io.NodeOutput(stack)


# -- Chat ------------------------------------------------------------------


def make_chat_node(chat_models: list[dict[str, Any]]) -> type[io.ComfyNode] | None:
    ids = [str(m["model"]) for m in chat_models]
    if not ids:
        return None
    preferred = next((i for i in CHAT_DEFAULTS if i in ids), ids[0])

    class SpicyChat(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="SpicyAPI_Chat",
                display_name="SpicyAPI Chat",
                category="SpicyAPI/Text",
                description=(
                    "Ask a SpicyAPI text model and get its answer as a string, for example to "
                    "write or refine a prompt. Images are sent along when the model reads images; "
                    "a model that does not is refused with nothing charged."
                ),
                inputs=[
                    io.Combo.Input("model", options=ids, default=preferred),
                    io.String.Input("prompt", multiline=True, default=""),
                    io.String.Input(
                        "system", multiline=True, default="", tooltip="Optional instructions for the model."
                    ),
                    io.Autogrow.Input(
                        "images",
                        template=io.Autogrow.TemplatePrefix(
                            io.Image.Input("image", optional=True), prefix="image_", min=0, max=8
                        ),
                        optional=True,
                    ),
                    io.Int.Input(
                        "max_tokens",
                        default=2048,
                        min=1,
                        max=200000,
                        tooltip="Upper bound on the answer length, reasoning included.",
                    ),
                    io.Float.Input(
                        "temperature",
                        default=-1.0,
                        min=-1.0,
                        max=2.0,
                        step=0.05,
                        round=0.01,
                        tooltip="-1 leaves it to the model.",
                        advanced=True,
                    ),
                    io.Int.Input(
                        "seed",
                        default=0,
                        min=0,
                        max=2**31 - 1,
                        control_after_generate=io.ControlAfterGenerate.fixed,
                        tooltip="Changing it asks again; the model may still answer the same way.",
                        advanced=True,
                    ),
                ],
                outputs=[io.String.Output("text", display_name="text")],
                hidden=[io.Hidden.unique_id],
                search_aliases=["llm", "gpt", "prompt", "spicyapi chat"],
            )

        @classmethod
        async def execute(
            cls,
            model: str,
            prompt: str,
            system: str,
            max_tokens: int,
            temperature: float,
            seed: int,
            images: Any = None,
        ) -> io.NodeOutput:
            api_key, _ = config.get_api_key()
            if not api_key:
                raise ValueError(NO_KEY_MESSAGE)
            if not prompt.strip():
                raise ValueError("The prompt is empty.")
            node_id = cls.hidden.unique_id if cls.hidden is not None else None
            async with SpicyClient(api_key, config.get_base_url(), interrupt_check=_interrupt_check) as client:
                pictures = [p for v in _socket_values(images) for p in media.split_image_batch(v)]

                async def build_body(reused: set[tuple[str, str]]) -> dict[str, Any]:
                    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                    if pictures:
                        sem = asyncio.Semaphore(UPLOAD_CONCURRENCY)
                        uris = await asyncio.gather(
                            *(
                                _encode_and_upload(
                                    client,
                                    media.encode_image,
                                    picture,
                                    reused_cache=reused,
                                    semaphore=sem,
                                )
                                for picture in pictures
                            )
                        )
                        for uri in uris:
                            content.append({"type": "image_url", "image_url": {"url": uri}})
                    messages: list[dict[str, Any]] = []
                    if system.strip():
                        messages.append({"role": "system", "content": system})
                    messages.append({"role": "user", "content": content if pictures else prompt})
                    built: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
                    if temperature >= 0:
                        built["temperature"] = temperature
                    return built

                reused_cache: set[tuple[str, str]] = set()
                body = await build_body(reused_cache)
                _show(node_id, "Asking...")
                try:
                    answer = await client.chat_completion(body, idempotency_key=str(uuid.uuid4()))
                except SpicyApiError as error:
                    if not (_is_stale_upload_error(error) and _evict_cached_uploads(reused_cache)):
                        raise
                    log.info("SpicyAPI: cached chat image rejected; re-uploading inputs once")
                    _show(node_id, "Re-uploading inputs...")
                    body = await build_body(set())
                    _show(node_id, "Asking...")
                    answer = await client.chat_completion(body, idempotency_key=str(uuid.uuid4()))
            choices = answer.get("choices") or []
            message = (choices[0] or {}).get("message") if choices else None
            text = (message or {}).get("content") if isinstance(message, dict) else None
            if isinstance(text, list):
                text = "".join(str(part.get("text") or "") for part in text if isinstance(part, dict))
            if not isinstance(text, str):
                raise ValueError("The model returned no text.")
            usage = answer.get("usage") or {}
            _show(node_id, f"{usage.get('total_tokens', '?')} tokens")
            return io.NodeOutput(text)

    return SpicyChat


def _badge_labels(specs: list[FieldSpec], badge: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Dropdown label -> pricing value, for the pricing fields whose labels differ from values."""
    fields = set(badge.get("fields") or [])
    labels: dict[str, dict[str, str]] = {}
    for spec in specs:
        if spec.kind != "combo" or spec.name not in fields:
            continue
        mapping = {
            label: (str(value).lower() if isinstance(value, bool) else str(value))
            for label, value in zip(spec.options, spec.option_values, strict=True)
            if value is not OMIT
        }
        if any(label != value for label, value in mapping.items()):
            labels[spec.name] = mapping
    return labels


def build_all(items: list[dict[str, Any]]) -> tuple[list[type[io.ComfyNode]], dict[str, Any]]:
    """Node classes for the catalogue, plus the price badge table keyed by node type."""
    nodes: list[type[io.ComfyNode]] = [SpicyLoRA, SpicyAPIWorkflowRun]
    badges: dict[str, Any] = {}
    seen: set[str] = set()
    chat_models: list[dict[str, Any]] = []
    for model in items:
        if model.get("enabled") is False:
            continue
        if model.get("modality") == "text" or "chat" in (model.get("tasks") or []):
            chat_models.append(model)
            continue
        node_id = node_id_for(str(model["model"]))
        if node_id in seen:
            log.warning("SpicyAPI: two models map to node type %s; keeping the first", node_id)
            continue
        try:
            node = make_model_node(model)
            node.GET_SCHEMA()  # fail here, per model, rather than taking the whole extension down
        except Exception as error:
            log.warning("SpicyAPI: skipped %s: %s", model.get("model"), error)
            continue
        seen.add(node_id)
        nodes.append(node)
        badge = badge_for(model)
        if badge:
            badge["labels"] = _badge_labels(build_fields(model.get("inputSchema") or {}), badge)
            badges[node_id] = badge
    chat = make_chat_node(chat_models)
    if chat is not None:
        nodes.append(chat)
    return nodes, badges
