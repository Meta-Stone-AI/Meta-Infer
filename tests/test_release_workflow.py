"""Run the release workflow's two guards against disposable, offline Git checkouts."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
import unittest


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
TAG = "v1.2.3-rc.1"


def first_step(job):
    # Only run the first Bash block in each job. Never invoke the build step.
    match = re.search(r"(?m)^        shell: bash\n        run: \|\n((?:          .*\n)+)", job)
    if not match:
        raise ValueError("Missing release workflow guard")
    return textwrap.dedent(match[1])


preflight, release = WORKFLOW.read_text().split("\n  release:\n")
PREFLIGHT = first_step(preflight.split("\n  preflight:\n")[1])
CHECKOUT = first_step(release)


class ReleaseWorkflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        # Drop any enclosing checkout, user configuration and credential helpers.
        self.env = {
            "HOME": temp.name,
            "PATH": os.environ["PATH"],
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "",
        }
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        (self.repo / "VERSION").write_text(TAG[1:] + "\n")
        self.git("add", "VERSION")
        self.git("commit", "-qm", "Set version")
        self.git("commit", "--allow-empty", "-qm", "Reviewed commit")
        self.git("checkout", "--detach", "-q")
        sha = self.git("rev-parse", "HEAD")
        self.env.update(
            GITHUB_EVENT_NAME="workflow_dispatch",
            GITHUB_REPOSITORY="tests/trusted",
            TRUSTED_REPOSITORY="tests/trusted",
            REF_TYPE="tag",
            REF_PROTECTED="true",
            GITHUB_REF="refs/tags/" + TAG,
            GITHUB_SHA=sha,
            EXPECTED_SHA=sha,
        )

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, env=self.env, text=True).strip()

    def check(self, script, expected=0, **changes):
        result = subprocess.run(
            ["bash", "-c", script], cwd=self.repo, env={**self.env, **changes}, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, expected, result.stderr)

    def test_lightweight_and_annotated_tags_resolve_to_reviewed_commit(self):
        self.git("tag", TAG)
        self.check(PREFLIGHT)
        self.check(CHECKOUT)
        self.git("tag", "-f", "-a", TAG, "-m", "Annotated candidate")
        self.assertNotEqual(self.git("rev-parse", TAG), self.env["EXPECTED_SHA"])
        self.check(PREFLIGHT)
        self.check(CHECKOUT)

    def test_preflight_rejects_branch_unprotected_tag_and_other_commit(self):
        self.git("tag", TAG)
        self.git("branch", TAG)
        for changes in (
            {"REF_TYPE": "branch", "GITHUB_REF": "refs/heads/" + TAG},
            {"REF_PROTECTED": "false"},
            {"REF_PROTECTED": ""},
            {"EXPECTED_SHA": self.git("rev-parse", "HEAD^")},
        ):
            with self.subTest(changes=changes):
                self.check(PREFLIGHT, 1, **changes)

    def test_checkout_rejects_wrong_head_or_retargeted_tag(self):
        self.git("tag", TAG)
        self.check(PREFLIGHT)
        self.git("checkout", "-q", "--detach", "HEAD^")
        self.check(CHECKOUT, 1)
        self.git("checkout", "-q", "--detach", self.env["EXPECTED_SHA"])
        self.git("tag", "-f", TAG, "HEAD^")
        self.check(CHECKOUT, 1)

    def test_checkout_rejects_version_mismatch_in_clean_tree(self):
        self.git("tag", "v1.2.3")
        self.env["GITHUB_REF"] = "refs/tags/v1.2.3"
        self.check(PREFLIGHT)
        self.check(CHECKOUT, 1)

    def test_checkout_rejects_untracked_files(self):
        self.git("tag", TAG)
        self.check(PREFLIGHT)
        (self.repo / "untracked").touch()
        self.check(CHECKOUT, 1)
