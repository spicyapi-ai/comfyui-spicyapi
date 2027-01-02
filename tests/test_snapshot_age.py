"""The release check on the age of the catalogue snapshot.

Only made-up files are checked here. Whether the real snapshot is recent is for the release to ask:
a test must not turn red because a week went by.
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOW = 1_800_000_000
DAY = 86400


def load_script():
    spec = importlib.util.spec_from_file_location("check_snapshot_age", ROOT / "scripts" / "check_snapshot_age.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SnapshotAgeTest(unittest.TestCase):
    def setUp(self):
        self.script = load_script()
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path = Path(home.name) / "snapshot.json"

    def problem(self, content, **kwargs):
        self.path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return self.script.problem(self.path, now=NOW, **kwargs)

    def test_a_recent_snapshot_passes(self):
        for age in (0, 6.9 * DAY, -3600):
            self.assertIsNone(self.problem({"fetchedAt": NOW - age, "items": [{}]}))

    def test_an_old_snapshot_is_stopped(self):
        snapshot = {"fetchedAt": NOW - 8 * DAY, "items": [{}]}
        self.assertIn("8.0 days old", self.problem(snapshot))
        self.assertIsNone(self.problem(snapshot, max_age_days=10))

    def test_a_snapshot_that_cannot_be_judged_is_stopped(self):
        self.assertIn("future", self.problem({"fetchedAt": NOW + 3 * DAY, "items": [{}]}))
        self.assertIn("no models", self.problem({"fetchedAt": NOW, "items": []}))
        for content in ({"items": [{}]}, {"fetchedAt": True, "items": [{}]}, {"fetchedAt": "today"}, []):
            self.assertIn("no fetchedAt", self.problem(content))
        self.assertIn("cannot be read", self.problem("{"))
        self.assertIn("cannot be read", self.script.problem(self.path.with_name("missing.json"), now=NOW))

    def test_the_exit_code_and_the_advice(self):
        for age, code, advice in ((0, 0, ""), (30 * DAY, 1, "update_snapshot.py")):
            self.path.write_text(json.dumps({"fetchedAt": time.time() - age, "items": [{}]}), encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.script.main([str(self.path)]), code)
            self.assertIn(advice, errors.getvalue())

    def test_publishing_runs_the_check_first(self):
        workflow = (ROOT / ".github" / "workflows" / "publish_action.yml").read_text(encoding="utf-8")
        check = workflow.index("scripts/check_snapshot_age.py")
        self.assertLess(check, workflow.index("publish-node-action"))


if __name__ == "__main__":
    unittest.main()
