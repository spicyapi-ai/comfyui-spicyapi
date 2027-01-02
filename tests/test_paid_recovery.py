"""A run that was paid for is collected, not paid for again.

The nodes and the client are the real ones; they talk to a small stand-in for SpicyAPI on 127.0.0.1
that counts the tasks it creates and replays an Idempotency-Key the way the API does.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import types
import unittest
from unittest import mock

try:
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer
except ImportError:  # pragma: no cover
    aiohttp = None

if aiohttp is not None:
    from spicyapi_nodes import runs
    from spicyapi_nodes.client import (
        SpicyApiError,
        SpicyNotDelivered,
        SpicyTaskFailed,
        SpicyWorkflowFailed,
        close_shared_session,
    )
    from spicyapi_nodes.fields import FieldSpec, OutputPlan

    from .test_upload_cache_retry import _install_comfy_stubs

API_KEY = "sk-spicy-test-0123456789"
PROMPT = "a lighthouse at dusk"


class InterruptProcessingException(Exception):
    """ComfyUI's own, which the nodes recognise by name."""


def envelope(data=None, *, status=200, code=None, msg="success", headers=None):
    body = {"code": code or status, "msg": msg, "data": data, "request_id": "req_test"}
    return web.json_response(body, status=status, headers=headers)


def refusal(status, code=None, headers=None, **data):
    return lambda request: envelope(data or None, status=status, code=code, msg="refused", headers=headers)


def page(status):
    """What a proxy answers on its own."""
    return lambda request: web.Response(status=status, text="<html>proxy</html>", content_type="text/html")


def proxy_json(request):
    return web.json_response({"code": 400, "message": "Bad Request"}, status=400)


def drop(request):
    request.transport.close()
    return web.Response()


class Backend:
    """Creates tasks and workflows, once per key and input, and serves their results."""

    def __init__(self):
        self.tasks: dict[str, dict] = {}
        self.keys: dict[str, tuple[str, str]] = {}
        self.creates: list[tuple[str, dict]] = []  # (key, body) of every submission that arrived
        self.calls: list[str] = []
        self.faults: dict[str, list] = {}
        self.price = "0.20"
        self.state = "succeeded"
        self.content_state = "present"

    def fail(self, route, *answers, after=False):
        """Answer the next calls of ``route`` like this, before or after doing the work."""
        self.faults.setdefault(route, []).extend((after, answer) for answer in answers)

    def count(self, route):
        return self.calls.count(route)

    async def handle(self, request):
        path = request.path
        route = next(
            (name for name, part in (("quote", "/quote"), ("create", "/createTask"), ("record", "/recordInfo"),
                                     ("run", "/workflows/run"), ("workflow", "/workflows/"), ("ticket", "/upload-url"),
                                     ("put", "/put/"), ("commit", "/commit"), ("asset", "/asset/"), ("chat", "/chat/"))
             if part in path),
            path,
        )  # fmt: skip
        raw = await request.read()
        body = json.loads(raw) if raw and route != "put" else {}
        self.calls.append(route)
        if "Idempotency-Key" in request.headers:
            self.creates.append((request.headers["Idempotency-Key"], body))
        after, fault = self.faults[route].pop(0) if self.faults.get(route) else (False, None)
        answer = getattr(self, route)(request, body) if fault is None or after else None
        if fault is not None:
            answer = fault(request)
        return await answer if asyncio.iscoroutine(answer) else answer

    def quote(self, request, body):
        return envelope({"estimatedCost": self.price, "maxCharge": self.price, "quoteId": f"quote-{self.price}"})

    def _accept(self, request, body, prefix):
        key = request.headers["Idempotency-Key"]
        same = json.dumps([body.get("model"), body.get("preset"), body["input"]], sort_keys=True)
        if key in self.keys:
            known, created_id = self.keys[key]
            return (created_id, None) if known == same else ("", envelope(status=409, msg="other input"))
        if body.get("expectedCost") not in (None, self.price):
            return "", envelope(status=409, code=40901, msg="the price changed")
        created_id = f"{prefix}_{len(self.tasks) + 1}"
        self.tasks[created_id] = body
        self.keys[key] = (same, created_id)
        return created_id, None

    def create(self, request, body):
        task_id, refused = self._accept(request, body, "job")
        location = {"Location": f"/api/v1/jobs/recordInfo?taskId={task_id}"}
        return refused or envelope({"taskId": task_id, "state": "queued"}, status=202, code=200, headers=location)

    def run(self, request, body):
        workflow_id, refused = self._accept(request, body, "wfr")
        return refused or envelope({"workflowId": workflow_id, "state": "running"}, status=202, code=200)

    def _output(self, request, created_id):
        url = f"{request.scheme}://{request.host}/asset/{created_id}.png"
        removed = self.content_state != "present"
        return None if removed else {"assets": [{"url": url, "mime": "image/png", "type": "image"}]}

    def record(self, request, body):
        task_id = request.query["taskId"]
        record = {"taskId": task_id, "state": self.state, "cost": self.price, "settled": True}
        record["contentState"] = self.content_state
        if self.state == "succeeded":
            record["output"] = self._output(request, task_id)
        else:
            record.update(errorCode="generation_failed", errorMessage="it failed", errorReason="minor_safety")
        return envelope(record)

    def workflow(self, request, body):
        workflow_id = request.path.rsplit("/", 1)[1]
        record = {"workflowId": workflow_id, "state": self.state, "output": self._output(request, workflow_id)}
        return envelope(record)

    def ticket(self, request, body):
        number = self.count("ticket")
        url = f"{request.scheme}://{request.host}/put/{number}"
        return envelope({"fileId": f"fil_{number}", "uploadUrl": url, "method": "PUT", "headers": {}})

    def put(self, request, body):
        return web.Response()

    def commit(self, request, body):
        return envelope({"uri": f"spicy://f/{request.path.split('/')[-2]}"})

    def asset(self, request, body):
        return web.Response(body=request.path.encode())

    def chat(self, request, body):
        answer = {"choices": [{"message": {"role": "assistant", "content": "an answer"}}]}
        return web.json_response(answer, headers={"X-Spicy-Task-Id": "job_chat"})


@unittest.skipIf(aiohttp is None, "aiohttp is not installed")
class PaidRecoveryTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.nodes = _install_comfy_stubs(self)
        self.nodes.media.encode_image = lambda image: (f"picture {image}".encode(), "image/png")
        self.nodes.media.decode_images = lambda blobs: (blobs, None)
        self.api = Backend()
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.api.handle)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.addAsyncCleanup(close_shared_session)
        base_url = str(self.server.make_url("")).rstrip("/")
        self.key = API_KEY
        self.limit = None
        self.cancel_when = None
        self.shown: list[str] = []
        environment = {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}

        async def no_sleep(seconds, check):
            await asyncio.sleep(0)
            self.interrupt()

        for patch in (
            mock.patch.dict(os.environ, environment),
            mock.patch("spicyapi_nodes.client.interruptible_sleep", new=no_sleep),
            mock.patch.object(self.nodes.config, "get_api_key", lambda: (self.key, "env")),
            mock.patch.object(self.nodes.config, "get_base_url", lambda: base_url),
            mock.patch.object(self.nodes.config, "get_max_cost_per_run", lambda: self.limit),
            mock.patch.object(self.nodes, "_interrupt_check", self.interrupt),
            mock.patch.object(self.nodes, "_show", lambda node_id, text: self.shown.append(text)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def interrupt(self):
        if self.cancel_when is not None and self.cancel_when():
            self.cancel_when = None
            raise InterruptProcessingException

    async def image(self, *, prompt=PROMPT, picture="cat", node_id="7", rerun=0):
        specs = [
            FieldSpec(name="prompt", label="prompt", kind="string", required=True),
            FieldSpec(name="image_url", label="image", kind="image", required=True),
        ]
        values = {"prompt": prompt, "image_url": picture}
        model = {"model": "acme/demo/edit"}
        return await self.nodes.run_model(model, specs, OutputPlan("image"), node_id, values, rerun=rerun)

    async def workflow(self, *, picture="cat", rerun=0):
        return await self.nodes.run_workflow_preset(
            preset="image-to-4k-upscale", prompt=PROMPT, image=picture, node_id="9", rerun=rerun
        )

    async def failing(self, run, kind=SpicyApiError):
        with self.assertLogs("spicyapi", "INFO") as logs, self.assertRaises(kind) as caught:
            await run
        for line in logs.output:
            self.assertNotIn(PROMPT, line)
            self.assertNotIn(API_KEY, line)
        self.assertNotIn(API_KEY, str(caught.exception))
        return caught.exception

    def assert_paid(self, tasks):
        self.assertEqual(len(self.api.tasks), tasks, "paid tasks")

    def assert_same_submission(self):
        (key, body), *rest = self.api.creates
        self.assertTrue(rest)
        for other_key, other_body in rest:
            self.assertEqual(other_key, key)
            self.assertEqual(other_body["input"], body["input"])

    # -- It is not known whether the task was created ----------------------

    async def test_lost_answers_are_asked_for_again_under_the_same_key(self):
        gone = [drop] * 4
        cases = {
            "connection dropped": gone,
            "gateway page": [page(502)] * 4,
            "a proxy's own 400 page": [page(400)],
            "a proxy's own 400 as JSON": [proxy_json],
            "an envelope that says 500": [refusal(500)] * 4,
            "then out of funds": [drop, refusal(402, 40201)],
            "then forbidden": [drop, refusal(403)],
            "then unauthorized": [drop, refusal(401)],
            "then rate limited": [drop, *[refusal(429)] * 3],
            "then invalid": [drop, refusal(400)],
            "an earlier request is still at work": [refusal(409, headers={"Retry-After": "2"})],
        }
        for name, answers in cases.items():
            with self.subTest(name):
                before = len(self.api.tasks)
                self.api.creates.clear()
                self.nodes._upload_cache.clear()
                self.api.fail("create", *answers, after=True)
                error = await self.failing(self.image(prompt=name))
                self.assertTrue(error.maybe_accepted)
                self.assertEqual(error.idempotency_key, self.api.creates[0][0])
                self.assertIn(error.idempotency_key, str(error))
                self.assertIn("not charged twice", str(error))

                # The upload is gone from the cache; the input must still be the one the key was used for.
                self.nodes._upload_cache.clear()
                uploads = self.api.count("ticket")
                images, task_id = await self.image(prompt=name)
                self.assertEqual(images, [f"/asset/{task_id}.png".encode()])
                self.assertEqual(len(self.api.tasks) - before, 1)
                self.assertEqual(self.api.count("ticket"), uploads)
                self.assert_same_submission()
                self.assertEqual(len(self.nodes._pending_runs), 0)

    async def test_an_earlier_request_still_at_work_does_not_end_the_run(self):
        # The task does not exist yet and the one that is being created uses the same key.
        self.api.fail("create", refusal(409, headers={"Retry-After": "2"}))
        error = await self.failing(self.image())
        self.assertTrue(error.maybe_accepted)
        self.assertIn("Run the node again unchanged", str(error))
        self.assertEqual(self.api.count("create"), 1)
        await self.image()
        self.assert_same_submission()
        self.assert_paid(1)

    async def test_a_key_that_is_taken_does_not_lead_to_a_second_task(self):
        self.api.fail("create", *[refusal(409)] * 2)
        for _ in range(2):
            error = await self.failing(self.image())
            self.assertFalse(error.maybe_accepted)
            self.assertIn("already in use", str(error))
            self.assertIn("change an input such as the seed", str(error))
        self.assertEqual(len({key for key, _ in self.api.creates}), 1)
        await self.image(rerun=1)
        self.assertEqual(len({key for key, _ in self.api.creates}), 2)
        self.assert_paid(1)

    async def test_a_run_that_keeps_being_refused_says_to_look_it_up_first(self):
        for run, route, lost in ((self.image, "create", 4), (self.workflow, "run", 4)):
            for code in (400, 40004):
                with self.subTest(route=route, code=code):
                    before = len(self.api.tasks)
                    self.api.creates.clear()
                    self.api.fail(route, *[drop] * lost)
                    first = await self.failing(run())
                    self.assertTrue(str(first).startswith("network request"))
                    self.api.fail(route, *[refusal(400, code)] * 3)
                    for _ in range(3):
                        error = await self.failing(run())
                        self.assert_look_up_first(error, f"idempotency key {first.idempotency_key}")
                        self.assertIn("not known whether", str(error))
                        self.assertEqual(len(self.nodes._pending_runs), 1)
                    self.assertEqual(len(self.api.tasks), before)
                    await run()
                    self.assertEqual(len(self.api.tasks) - before, 1)
                    self.assert_same_submission()

    async def test_a_task_that_is_not_found_says_to_look_it_up_first(self):
        for run, route, name in ((self.image, "record", "task job"), (self.workflow, "workflow", "workflow wfr")):
            with self.subTest(route):
                before = len(self.api.tasks)
                self.api.fail(route, *[refusal(404)] * 3)
                for _ in range(3):
                    error = await self.failing(run())
                    self.assert_look_up_first(error, f"{name}_{before + 1}")
                    self.assertEqual(len(self.nodes._pending_runs), 1)
                await run()
                self.assertEqual(len(self.api.tasks) - before, 1)

    def assert_look_up_first(self, error, name):
        text = str(error)
        logs = "the console logs (https://spicyapi.ai/console/logs)"
        self.assertTrue(text.startswith(f"Look for {name} in {logs} first"), text)
        self.assertIn("changing an input such as the seed", text)
        self.assertIn("SpicyAPI answered: refused", text)
        self.assertNotIn("Run the node again", text)

    async def test_a_404_that_is_not_about_the_task_still_says_to_run_again(self):
        # File storage has lost the link, or a proxy does not know the address.
        for route, answer in (("asset", page(404)), ("record", page(404))):
            with self.subTest(route):
                before = len(self.api.tasks)
                self.api.fail(route, answer)
                error = await self.failing(self.image())
                self.assertNotIn("Look for", str(error))
                self.assertIn("to collect its result without paying again", str(error))
                await self.image()
                self.assertEqual(len(self.api.tasks) - before, 1)

    async def test_a_run_that_was_turned_away_goes_on_under_its_key(self):
        for code in (429, 42901):
            for run, route in ((self.image, "create"), (self.workflow, "run")):
                with self.subTest(code=code, route=route):
                    before = len(self.api.tasks)
                    self.api.creates.clear()
                    self.api.fail(route, *[refusal(429, code)] * 4)
                    error = await self.failing(run())
                    self.assertFalse(error.maybe_accepted)
                    self.assertIn("Nothing was charged", str(error))
                    self.assertNotIn("not known whether", str(error))
                    # Nothing exists yet, so the price and the uploads are fresh; only the key stays.
                    self.api.price = f"0.{code}"
                    self.nodes._upload_cache.clear()
                    uploads = self.api.count("ticket")
                    await run()
                    self.assertEqual(self.api.count("ticket"), uploads + 1)
                    self.assertEqual(len({key for key, _ in self.api.creates}), 1)
                    self.assertEqual(len(self.api.creates), 5)
                    self.assertEqual(len(self.api.tasks) - before, 1)
                    self.assertEqual(len(self.nodes._pending_runs), 0)

    async def test_an_accepted_answer_that_breaks_off_is_followed_by_its_header(self):
        def cut_short(request):
            headers = {"Location": "/api/v1/jobs/recordInfo?taskId=job_1"}
            return web.Response(status=202, text='{"code":200,"da', headers=headers)

        self.api.fail("create", cut_short, after=True)
        _, task_id = await self.image()
        self.assertEqual(task_id, "job_1")
        self.assert_paid(1)

    async def test_a_task_id_on_an_error_answer_is_not_believed(self):
        def refused_with_id(request):
            headers = {"Location": "/api/v1/jobs/recordInfo?taskId=job_other", "X-Spicy-Task-Id": "job_other"}
            return envelope(status=402, code=40201, msg="refused", headers=headers)

        self.api.fail("create", refused_with_id)
        error = await self.failing_quietly(self.image())
        self.assertEqual(error.task_id, "")
        self.assertEqual(len(self.nodes._pending_runs), 0)

    async def test_an_accepted_answer_without_an_id_is_asked_for_again(self):
        for data in ({}, None, []):
            with self.subTest(data=data):
                before = len(self.api.tasks)
                self.api.creates.clear()
                self.api.fail("create", lambda request, data=data: envelope(data), after=True)
                await self.failing(self.image(prompt=f"{PROMPT} {data}"))
                await self.image(prompt=f"{PROMPT} {data}")
                self.assertEqual(len(self.api.tasks) - before, 1)
                self.assert_same_submission()

    async def test_a_new_price_does_not_lead_to_a_second_task(self):
        self.api.fail("create", *[drop] * 4)  # never arrived
        await self.failing(self.image())
        self.api.price = "0.30"
        await self.image()
        self.assert_paid(1)
        self.assertEqual(len({key for key, _ in self.api.creates}), 1)

    async def test_the_cost_limit_still_applies_to_a_run_that_may_not_exist(self):
        from decimal import Decimal

        self.api.fail("create", *[drop] * 4)
        await self.failing(self.image())
        self.limit = Decimal("0.10")
        error = await self.failing(self.image(), ValueError)
        self.assertIn("above your limit", str(error))
        self.assertNotIn("Nothing was charged", str(error))
        self.assert_paid(0)
        self.limit = None
        await self.image()
        self.assert_paid(1)

    async def test_an_expired_key_stops_instead_of_paying_again(self):
        self.api.fail("create", *[drop] * 4, after=True)
        first = await self.failing(self.image())
        now = time.time()
        with mock.patch.object(runs.time, "time", lambda: now + 24 * 3600):
            for _ in range(2):
                with self.assertRaises(SpicyApiError) as caught:
                    await self.image()
                self.assertIn("too old", str(caught.exception))
                self.assertIn("change an input such as the seed", str(caught.exception))
                self.assertEqual(caught.exception.idempotency_key, first.idempotency_key)
            self.assert_paid(1)
            await self.image(rerun=1)  # the way out that the message names
        self.assert_paid(2)

    async def test_a_known_task_is_collected_however_old_it_is(self):
        self.api.fail("asset", page(403))
        await self.failing(self.image())
        now = time.time()
        with mock.patch.object(runs.time, "time", lambda: now + 5 * 24 * 3600):
            await self.image()
        self.assert_paid(1)

    # -- The task is known, its result has not arrived ----------------------

    async def test_an_undelivered_result_is_collected_without_paying_again(self):
        broken = mock.Mock(side_effect=[OSError("cannot identify image file")])
        cases = {
            "expired link": (lambda: self.api.fail("asset", page(403)), SpicyApiError),
            "storage down": (lambda: self.api.fail("asset", *[page(500)] * 4), SpicyApiError),
            "decode": (lambda: setattr(self.nodes.media, "decode_images", broken), SpicyNotDelivered),
            "polling refused": (lambda: self.api.fail("record", refusal(401)), SpicyApiError),
        }
        decode = self.nodes.media.decode_images
        for name, (arrange, kind) in cases.items():
            with self.subTest(name):
                before = len(self.api.tasks)
                arrange()
                error = await self.failing(self.image(prompt=name), kind)
                self.assertEqual(error.task_id, f"job_{before + 1}")
                self.assertIn(error.task_id, str(error))
                self.assertIn("without paying again", str(error))

                self.nodes.media.decode_images = decode
                self.nodes._upload_cache.clear()
                self.limit = 0  # the run is paid for; no limit and no price apply to it any more
                self.api.calls.clear()
                images, task_id = await self.image(prompt=name)
                self.limit = None
                self.assertEqual(task_id, error.task_id)
                self.assertEqual(images, [f"/asset/{task_id}.png".encode()])
                self.assertEqual(self.api.calls, ["record", "asset"])
                self.assertIn("without a new charge", self.shown[-1])
                self.assertEqual(len(self.api.tasks) - before, 1)

    async def test_a_decode_error_keeps_its_cause_and_stays_a_value_error(self):
        cause = OSError("disk full")
        with mock.patch.object(self.nodes.media, "decode_images", side_effect=cause):
            error = await self.failing(self.image(), ValueError)
        self.assertIs(error.__cause__, cause)
        self.assertIn("disk full", str(error))

    async def test_a_storage_refusal_does_not_blame_the_key(self):
        self.api.fail("asset", page(403))
        error = await self.failing(self.image())
        self.assertIn("your API key is fine", str(error))
        self.assertNotIn("lacks the permission", str(error))
        self.assertEqual(self.api.count("asset"), 1)

    async def test_a_delivered_run_is_not_remembered(self):
        await self.image()
        await self.image()
        self.assertNotIn("without a new charge", self.shown[-1])
        self.assert_paid(2)
        self.assertEqual(len(self.nodes._pending_runs), 0)

    async def test_a_failed_task_is_over(self):
        self.api.fail("asset", page(403))
        await self.failing(self.image())
        self.api.state = "failed"
        with self.assertRaises(SpicyTaskFailed) as caught:
            await self.image()
        self.assertEqual(caught.exception.task_id, "job_1")
        self.assertEqual(caught.exception.reason, "minor_safety")
        self.assertIn("minor_safety", str(caught.exception))
        self.api.state = "succeeded"
        await self.image()
        self.assert_paid(2)

    async def test_a_removed_result_is_over_and_says_what_the_next_run_costs(self):
        for state in ("expired", "purged"):
            with self.subTest(state):
                before = len(self.api.tasks)
                self.api.fail("asset", page(403))
                await self.failing(self.image())
                self.api.content_state = state
                with self.assertRaises(SpicyNotDelivered) as caught:
                    await self.image()
                self.assertIn("expired or was deleted", str(caught.exception))
                self.assertIn("new paid run", str(caught.exception))
                self.assertNotIn("without paying again", str(caught.exception))
                self.api.content_state = "present"
                await self.image()
                self.assertEqual(len(self.api.tasks) - before, 2)

    # -- Cancelling ---------------------------------------------------------

    async def test_a_cancelled_run_is_collected_later(self):
        def cancelled_after(route):
            seen = self.api.count(route)
            return lambda: self.api.count(route) > seen

        for name, route, fault, told in (
            ("waiting", "record", None, "keeps running"),
            ("submitting", "create", ("create", drop), "may have been submitted"),
            ("downloading", "asset", ("asset", page(503)), "was charged"),
        ):
            with self.subTest(name):
                before = len(self.api.tasks)
                if fault:
                    self.api.fail(*fault, after=True)
                self.api.state = "running" if name == "waiting" else "succeeded"
                self.cancel_when = cancelled_after(route)
                error = await self.failing(self.image(prompt=name), InterruptProcessingException)
                self.assertEqual(str(error), "")
                self.assertIn(told, self.shown[-1])
                self.api.state = "succeeded"
                _, task_id = await self.image(prompt=name)
                self.assertEqual(task_id, f"job_{before + 1}")
                self.assertEqual(len(self.api.tasks) - before, 1)

    async def test_cancelling_before_anything_was_sent_leaves_nothing_behind(self):
        self.cancel_when = lambda: self.api.count("quote") == 1
        with self.assertRaises(InterruptProcessingException):
            await self.image()
        self.assertEqual(len(self.nodes._pending_runs), 0)
        self.assertEqual(self.api.creates, [])

    async def test_cancelling_after_a_clear_refusal_leaves_nothing_behind(self):
        self.api.fail("create", refusal(429))
        self.cancel_when = lambda: self.api.count("create") == 1
        with self.assertRaises(InterruptProcessingException):
            await self.image()
        self.assertEqual(len(self.nodes._pending_runs), 0)

    # -- Which runs are the same --------------------------------------------

    async def test_a_changed_input_or_seed_is_another_run(self):
        for change in ({"prompt": "a harbour at dawn"}, {"picture": "dog"}, {"rerun": 1}):
            with self.subTest(change):
                before = len(self.api.tasks)
                self.api.fail("asset", page(403))
                await self.failing(self.image())
                await self.image(**change)
                self.assertEqual(len(self.api.tasks) - before, 2)
                _, task_id = await self.image()  # going back collects the first one
                self.assertEqual(task_id, f"job_{before + 1}")
                self.assertEqual(len(self.api.tasks) - before, 2)

    async def test_another_key_is_another_run(self):
        self.api.fail("asset", page(403))
        await self.failing(self.image())
        self.key = "sk-spicy-other"
        await self.image()
        self.assert_paid(2)

    async def test_identical_nodes_each_get_their_own_result(self):
        self.api.fail("asset", page(403), page(403))
        first = await asyncio.gather(self.image(node_id="7"), self.image(node_id="8"), return_exceptions=True)
        self.assertEqual([type(error) for error in first], [SpicyApiError, SpicyApiError])
        again = await asyncio.gather(self.image(node_id="7"), self.image(node_id="8"))
        self.assertEqual([task_id for _, task_id in again], [error.task_id for error in first])
        self.assert_paid(2)

    async def test_a_run_in_progress_is_not_taken_over(self):
        # The same node queued twice: the second run finds the first one busy and is a run of its own.
        ids = [task_id for _, task_id in await asyncio.gather(self.image(), self.image())]
        self.assertEqual(sorted(ids), ["job_1", "job_2"])

    async def test_a_node_whose_id_changed_still_finds_its_run(self):
        self.api.fail("asset", page(403))
        await self.failing(self.image(node_id="7"))
        await self.image(node_id="31")
        self.assert_paid(1)

    # -- Clear refusals -----------------------------------------------------

    async def failing_quietly(self, run, kind=SpicyApiError):
        with self.assertNoWarnings(), self.assertRaises(kind) as caught:
            await run
        return caught.exception

    def assertNoWarnings(self):
        return mock.patch.object(self.nodes.log, "warning", side_effect=AssertionError("unexpected warning"))

    async def test_a_clear_refusal_is_over_and_never_resent(self):
        for status, code, advice in (
            (402, 40201, "Add funds"),
            (402, 40202, "spending limit"),
            (403, 403, "lacks the permission"),
            (403, 40301, "Allow this model"),
            (403, 40302, "allowlist"),
            (403, 40303, "region"),
            (403, 40309, "18 years old"),
            (403, 40310, "verified its email"),
            (400, 40004, "parameter combination"),
        ):
            with self.subTest(code=code):
                self.api.creates.clear()
                self.api.calls.clear()
                self.api.fail("create", refusal(status, code))
                error = await self.failing_quietly(self.image())
                self.assertEqual((error.status, error.code), (status, code))
                self.assertIn(advice, str(error))
                self.assertFalse(error.maybe_accepted)
                self.assertNotIn("not known whether", str(error))
                self.assertEqual(self.api.count("create"), 1)
                self.assertEqual(len(self.nodes._pending_runs), 0)

    async def test_the_reason_of_a_refusal_is_passed_on(self):
        self.api.fail("create", refusal(403, 403, reason="minor_safety"))
        error = await self.failing_quietly(self.image())
        self.assertEqual(error.reason, "minor_safety")
        self.assertIn("minor_safety", str(error))
        self.assertNotIn("lacks the permission", str(error))

    async def test_an_expired_cached_upload_is_sent_again_only_after_a_clear_refusal(self):
        await self.image()
        self.api.creates.clear()
        self.api.fail("create", refusal(400))
        await self.image()
        keys = [key for key, _ in self.api.creates]
        self.assertEqual(len(set(keys)), 2)
        self.assert_paid(2)

        self.api.creates.clear()
        self.api.fail("create", page(400), after=True)
        await self.failing(self.image())
        self.assertEqual(len(self.api.creates), 1)
        await self.image()
        self.assert_same_submission()
        self.assert_paid(3)

    # -- Workflows ----------------------------------------------------------

    async def test_workflows_are_collected_too(self):
        cases = {
            "answer lost": lambda: self.api.fail("run", *[drop] * 4, after=True),
            "answer garbled": lambda: self.api.fail("run", page(202), after=True),
            "expired link": lambda: self.api.fail("asset", page(403)),
            "polling refused": lambda: self.api.fail("workflow", refusal(403)),
        }
        for number, (name, arrange) in enumerate(cases.items(), 1):
            with self.subTest(name):
                arrange()
                error = await self.failing(self.workflow())
                self.assertTrue(error.idempotency_key)
                if "answer" not in name:
                    self.assertEqual(error.workflow_id, f"wfr_{number}")
                    self.assertIn(error.workflow_id, str(error))
                self.nodes._upload_cache.clear()
                uploads = self.api.count("ticket")
                outputs = await self.workflow()
                self.assertEqual(outputs[3], f"wfr_{number}")
                self.assertEqual(self.api.count("ticket"), uploads)
                self.assert_paid(number)

    async def test_an_unanswered_workflow_does_not_promise_a_single_charge(self):
        self.api.fail("run", *[drop] * 4, refusal(400), after=True)
        unanswered = await self.failing(self.workflow())
        for text in ("Wait a little", "console logs", "usually gets the original run back", "cannot be ruled out"):
            self.assertIn(text, str(unanswered))
        refused = await self.failing(self.workflow())
        self.assertIn("usually gets the original run back", str(refused))
        for error in (unanswered, refused):
            self.assertIn(error.idempotency_key, str(error))
            self.assertNotIn("not charged twice", str(error))
            self.assertNotIn("without paying again", str(error))

        # With its ID known there is nothing to send again, and a task is created together with its key.
        self.api.fail("workflow", refusal(401))
        self.assertIn("without paying again", str(await self.failing(self.workflow())))
        self.api.fail("create", *[drop] * 4, after=True)
        self.assertIn("not charged twice", str(await self.failing(self.image())))

    async def test_cancelling_an_unanswered_workflow_points_to_the_logs(self):
        self.api.fail("run", drop, after=True)
        self.cancel_when = lambda: self.api.count("run") == 1
        with self.assertLogs("spicyapi", "WARNING") as logs, self.assertRaises(InterruptProcessingException):
            await self.workflow()
        self.assertIn("check the console logs", self.shown[-1])
        self.assertIn("usually gets the original run back", logs.output[-1])
        self.assertNotIn("not charged twice", logs.output[-1])

    async def test_a_cancelled_workflow_is_collected_and_a_failed_one_is_over(self):
        self.api.state = "running"
        self.cancel_when = lambda: self.api.count("workflow") == 1
        await self.failing(self.workflow(), InterruptProcessingException)
        self.assertIn("wfr_1", self.shown[-1])
        self.api.state = "failed"
        with self.assertRaises(SpicyWorkflowFailed) as caught:
            await self.workflow()
        self.assertEqual(caught.exception.workflow_id, "wfr_1")
        self.api.state = "succeeded"
        await self.workflow()
        self.assert_paid(2)

    async def test_the_seed_of_the_workflow_node_starts_another_run(self):
        node = self.nodes.SpicyAPIWorkflowRun
        arguments = {"preset": "image-to-4k-upscale", "prompt": PROMPT, "image": "cat"}
        self.api.fail("asset", page(403))
        await self.failing(node.execute(**arguments, seed=1))
        await node.execute(**arguments, seed=2)
        self.assert_paid(2)
        self.assertEqual((await node.execute(**arguments, seed=1)).values[3], "wfr_1")
        self.assert_paid(2)

    async def test_the_rerun_seed_of_a_model_node_starts_another_run(self):
        schema = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
        node = self.nodes.make_model_node(
            {"model": "acme/demo/text-to-image", "modality": "image", "tasks": ["text-to-image"], "inputSchema": schema}
        )
        node.hidden = types.SimpleNamespace(unique_id="7")
        rerun = self.nodes.RERUN_SEED
        self.api.fail("asset", page(403))
        await self.failing(node.execute(prompt=PROMPT, **{rerun: 1}))
        await node.execute(prompt=PROMPT, **{rerun: 2})
        self.assert_paid(2)
        await node.execute(prompt=PROMPT, **{rerun: 1})
        self.assert_paid(2)
        self.assertNotIn(rerun, self.api.creates[0][1]["input"])

    # -- Chat ---------------------------------------------------------------

    async def ask(self):
        node = self.nodes.make_chat_node([{"model": "acme/demo/chat"}])
        return await node.execute("acme/demo/chat", PROMPT, "", 64, -1.0, 0)

    async def test_a_lost_chat_answer_says_that_it_cannot_be_fetched_again(self):
        self.api.fail("chat", *[drop] * 4, after=True)
        with self.assertRaises(SpicyApiError) as caught:
            await self.ask()
        self.assertEqual(len({key for key, _ in self.api.creates}), 1)
        self.assertEqual(caught.exception.idempotency_key, self.api.creates[0][0])
        self.assertIn("may have been charged", str(caught.exception))
        self.assertIn("charged on its own", str(caught.exception))
        self.assertNotIn("without paying again", str(caught.exception))

    async def test_a_broken_chat_answer_names_its_task(self):
        named = {"X-Spicy-Task-Id": "job_chat"}

        def garbled(request):
            return web.Response(text='{"choi', content_type="application/json", headers=named)

        def unfinished(request):
            text = 'data: {"choices":[{"index":0,"delta":{"content":"Par"}}]}\n\n'
            return web.Response(text=text, content_type="text/event-stream", headers=named)

        def cut_off(content_type):
            async def answer(request):
                response = web.StreamResponse(headers={**named, "Content-Type": content_type})
                await response.prepare(request)
                await response.write(b'data: {"choices":[{"index":0,"delta":{"content":"Par"}}]}\n\n')
                await asyncio.sleep(0.01)
                request.transport.close()
                return response

            return answer

        for name, answers in {
            "garbled body": [garbled],
            "stream without an end": [unfinished],
            "stream cut off": [cut_off("text/event-stream")],
            "body cut off, then no answer": [cut_off("application/json"), *[drop] * 3],
        }.items():
            with self.subTest(name):
                self.api.fail("chat", *answers)
                with self.assertRaises(SpicyApiError) as caught:
                    await self.ask()
                self.assertFalse(self.api.faults["chat"])
                error = caught.exception
                self.assertEqual(error.task_id, "job_chat")
                self.assertIn(f"(task job_chat, idempotency key {error.idempotency_key})", str(error))

    async def test_a_task_id_on_a_refused_chat_request_is_not_believed(self):
        error = {"message": "refused", "type": "insufficient_quota", "code": "insufficient_balance"}
        headers = {"X-Spicy-Task-Id": "job_other"}
        self.api.fail("chat", lambda request: web.json_response({"error": error}, status=402, headers=headers))
        with self.assertRaises(SpicyApiError) as caught:
            await self.ask()
        self.assertEqual(caught.exception.task_id, "")

    async def test_a_refused_chat_request_was_not_charged(self):
        def compat(status, kind, code):
            error = {"message": "refused", "type": kind, "code": code}
            return lambda request: web.json_response({"error": error}, status=status)

        for status, kind, code, advice in (
            (402, "insufficient_quota", "insufficient_balance", "Add funds"),
            (402, "insufficient_quota", "spend_cap_exceeded", "spending limit"),
            (403, "permission_error", "model_not_allowed", "Allow this model"),
            (403, "permission_error", "ip_not_allowed", "allowlist"),
            (400, "invalid_request_error", "minor_safety", "minor_safety"),
            (503, "server_error", "upstream_failed", "refunded"),
        ):
            with self.subTest(code):
                self.api.calls.clear()
                self.api.fail("chat", compat(status, kind, code))
                with self.assertRaises(SpicyApiError) as caught:
                    await self.ask()
                self.assertEqual(self.api.count("chat"), 1)
                self.assertIn(advice, str(caught.exception))
                self.assertFalse(caught.exception.maybe_accepted)
                self.assertNotIn("may have been charged", str(caught.exception))

    async def test_an_unreachable_api_does_not_talk_about_charges(self):
        await self.server.close()
        with self.assertRaises(SpicyApiError) as caught:
            await self.ask()
        self.assertFalse(caught.exception.maybe_accepted)
        self.assertNotIn("charged", str(caught.exception))

    async def test_cancelling_a_chat_request_says_what_it_may_cost(self):
        self.api.fail("chat", drop, after=True)
        self.cancel_when = lambda: self.api.count("chat") == 1
        await self.failing(self.ask(), InterruptProcessingException)
        self.assertIn("may have been charged", self.shown[-1])


@unittest.skipIf(aiohttp is None, "aiohttp is not installed")
class RunMemoryTest(unittest.TestCase):
    def pending(self, identity="same", node_id="7", **kwargs):
        return runs.PendingRun("task", "group", identity, node_id, {"prompt": PROMPT}, "key", **kwargs)

    def test_a_run_is_handed_out_once_and_to_its_own_node_first(self):
        memory = runs.RunMemory()
        first, second = memory.add(self.pending(node_id="7")), memory.add(self.pending(node_id="8"))
        self.assertFalse(memory.has_unclaimed("group"))
        self.assertIsNone(memory.claim("same", "7"))
        memory.release(first)
        memory.release(second)
        self.assertIs(memory.claim("same", "8"), second)
        self.assertIs(memory.claim("same", "8"), first)
        self.assertIsNone(memory.claim("same", "8"))

    def test_the_memory_is_bounded_and_keeps_what_is_being_worked_on(self):
        memory = runs.RunMemory(limit=2)
        busy = memory.add(self.pending("busy"))
        old = memory.add(self.pending("old", created_id="job_old"))
        memory.release(old)
        with self.assertLogs("spicyapi", "WARNING") as logs:
            memory.release(memory.add(self.pending("new")))
        self.assertEqual(len(memory), 2)
        self.assertIsNone(memory.claim("old", "7"))
        self.assertIsNotNone(memory.claim("new", "7"))
        memory.release(busy)
        self.assertIs(memory.claim("busy", "7"), busy)
        self.assertIn("job_old", logs.output[0])
        self.assertNotIn(PROMPT, logs.output[0])

    def test_a_run_does_not_print_its_input(self):
        self.assertNotIn(PROMPT, repr(self.pending()))

    def test_links_are_the_same_when_only_their_signature_differs(self):
        link = "https://files.example.com/a.png?{}X-Amz-Date=2027&X-Amz-Signature={}"
        self.assertEqual(runs.digest(link.format("", "abc")), runs.digest(link.format("", "def")))
        self.assertNotEqual(runs.digest(link.format("v=1&", "abc")), runs.digest(link.format("v=2&", "abc")))

    def test_uploads_are_the_same_when_their_content_is(self):
        one, other = runs.UploadedFile("spicy://f/1", "image/png:aa"), runs.UploadedFile("spicy://f/2", "image/png:aa")
        self.assertEqual(runs.digest({"image_url": one}), runs.digest({"image_url": other}))
        self.assertNotEqual(runs.digest({"image_url": one}), runs.digest({"image_url": "spicy://f/1"}))
        self.assertEqual(json.dumps({"image_url": one}), '{"image_url": "spicy://f/1"}')


if __name__ == "__main__":
    unittest.main()
