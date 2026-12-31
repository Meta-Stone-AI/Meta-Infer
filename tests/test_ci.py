"""Static workflow contracts and offline tests of the unprivileged dispatch guard."""

from pathlib import Path
import re
import subprocess
import textwrap
import unittest


CI = Path(__file__).resolve().parents[1] / ".github"
VERIFY = (CI / "workflows/verify.yml").read_text()
RELEASE = (CI / "workflows/release.yml").read_text()
PREPARE = (CI / "release-inputs.sh").read_text()
CHECKOUT = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"


def shell_steps(workflow):
    # The CPU suite must remain usable with just the Python standard library.
    return [
        textwrap.dedent(block)
        for block in re.findall(r"(?m)^        run: \|\n((?:          .*\n)+)", workflow)
    ]


class WorkflowTests(unittest.TestCase):
    def test_root_readme_is_repository_homepage(self):
        self.assertTrue((CI.parent / "README.md").is_file())
        self.assertFalse(any(p.stem.lower() == "readme" for p in CI.iterdir() if p.is_file()))

    def test_only_pinned_checkout_and_read_only_permissions(self):
        self.assertEqual({p.name for p in (CI / "workflows").iterdir()}, {"release.yml", "verify.yml"})
        for workflow in (VERIFY, RELEASE):
            self.assertEqual(re.findall(r"(?m)^\s+uses: (.+)$", workflow), [CHECKOUT])
            self.assertIn("persist-credentials: false", workflow)
            self.assertIn("\npermissions:\n  contents: read\n\n", workflow)
            self.assertNotRegex(workflow, r"secrets\.|: write\b|pull_request_target|\bservices:|\bcontainer:")
            self.assertNotIn("write-all", workflow)
            self.assertEqual(workflow.count("run: |"), len(shell_steps(workflow)))

    def test_cpu_is_unprivileged(self):
        self.assertIn('  push:\n    branches: ["**"]', VERIFY)
        self.assertIn("  pull_request:\n    types: [opened, reopened, synchronize]", VERIFY)
        self.assertEqual(re.findall(r"runs-on: (.+)", VERIFY), ["metainfer-cpu-py312"])
        self.assertNotRegex(VERIFY, r"docker|sm120|/opt/|SOURCE_DIR|release|replay|\.tar\.gz|\bvars\.")
        [script] = shell_steps(VERIFY)
        self.assertEqual(
            script.splitlines()[-5:],
            [
                "make test",
                "make docs-check",
                "make lint",
                "make docs-site",
                "python3 -B tools/build_context.py --check",
            ],
        )

    def test_release_has_no_automatic_trigger_or_publication(self):
        triggers = RELEASE.split('"on":\n')[1].split("\npermissions:")[0]
        self.assertEqual(re.findall(r"(?m)^  (\w+):", triggers), ["workflow_dispatch"])
        self.assertIn("required: true", triggers)
        self.assertIn("EXPECTED_SHA: ${{ github.event.inputs.sha }}", RELEASE)
        self.assertIn("REF_PROTECTED: ${{ github.ref_protected }}", RELEASE)
        self.assertIn("TRUSTED_REPOSITORY: ${{ vars.METAINFER_TRUSTED_RELEASE_REPOSITORY }}", RELEASE)
        preflight, release = RELEASE.split("\n  release:\n")
        self.assertIn("runs-on: metainfer-cpu-py312", preflight)
        self.assertNotIn("uses:", preflight)
        for check in (
            "needs: preflight",
            "github.event_name == 'workflow_dispatch'",
            "github.repository == vars.METAINFER_TRUSTED_RELEASE_REPOSITORY",
            "github.ref_type == 'tag'",
            "github.ref_protected == true",
            "github.event.inputs.sha == github.sha",
            "runs-on: metainfer-release-sm120",
            "ref: ${{ github.ref }}",
        ):
            self.assertIn(check, release)
        verify, build = shell_steps(release)
        self.assertIn('git rev-parse --verify "$GITHUB_REF^{commit}"', verify)
        self.assertIn('test "$(git rev-parse --verify HEAD)" = "$EXPECTED_SHA"', verify)
        self.assertIn('test "$GITHUB_REF" = "refs/tags/v$(cat VERSION)"', verify)
        self.assertEqual(build.splitlines()[-2:], ["source .github/release-inputs.sh", "make release"])
        self.assertNotRegex(RELEASE + PREPARE, r"\b(?:push|publish|upload|curl|wget|login)\b|--push|git tag")

    def test_manual_guard_rejects_untrusted_events(self):
        [guard] = shell_steps(RELEASE.split("\n  release:\n")[0])
        self.assertNotIn("${{", guard)
        valid = {
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_REPOSITORY": "tests/trusted",
            "TRUSTED_REPOSITORY": "tests/trusted",
            "REF_TYPE": "tag",
            "REF_PROTECTED": "true",
            "GITHUB_REF": "refs/tags/v1.1.0-rc.1",
            "GITHUB_SHA": "a" * 40,
            "EXPECTED_SHA": "a" * 40,
        }
        for changes in (
            {},
            {"GITHUB_EVENT_NAME": "pull_request"},
            {"GITHUB_EVENT_NAME": "push"},
            {"GITHUB_REPOSITORY": "elsewhere/clone"},
            {"TRUSTED_REPOSITORY": ""},
            {"REF_TYPE": "branch"},
            {"REF_PROTECTED": "false"},
            {"REF_PROTECTED": ""},
            {"GITHUB_REF": "refs/heads/v1.1.0"},
            {"GITHUB_REF": "refs/tags/vtest"},
            {"EXPECTED_SHA": "b" * 40},
            {"EXPECTED_SHA": "a" * 7, "GITHUB_SHA": "a" * 7},
        ):
            with self.subTest(changes=changes):
                result = subprocess.run(["bash", "-c", guard], env={**valid, **changes}, capture_output=True)
                self.assertEqual(result.returncode, 1 if changes else 0, result.stderr)

    def test_offline_inputs_and_shell_syntax(self):
        for key in ("GLM54", "DSV41", "FLASHINFER", "FLASH_FP8", "FLASH_NVFP4", "STEP5_PREVIEW"):
            self.assertIn(f"export METAINFER_{key}_SOURCE_DIR=", PREPARE)
        self.assertIn('export METAINFER_STEP5_ARCHIVE="$inputs/preview.tar.gz"', PREPARE)
        self.assertIn('cp "$inputs/hpc.tar.gz" hpc.tar.gz', PREPARE)
        self.assertEqual(PREPARE.count("docker image inspect"), 1)
        examples = re.findall(r"```bash\n(.*?)```", (CI / "WORKFLOWS.md").read_text(), re.DOTALL)
        for script in [*shell_steps(VERIFY), *shell_steps(RELEASE), PREPARE, *examples]:
            self.assertNotIn("${{", script)
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
