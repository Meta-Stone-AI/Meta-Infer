"""Exercise the documented entrypoints without an engine or network."""

import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def pages():
    for pattern in (
        "*.md",
        "docs/**/*.md",
        "benchmarks/README*.md",
        "models/**/README*.md",
        "kernels/**/README*.md",
        ".github/WORKFLOWS*.md",
    ):
        for path in ROOT.glob(pattern):
            if "optimizations" not in path.parts:
                yield path


class Examples(unittest.TestCase):
    def test_glm_frontend(self):
        roles = json.loads((ROOT / "models/glm53/profiles/glm53.json").read_text())["roles"]
        p, d = roles["prefill"], roles["decode"]
        host, decoder = "192.0.2.10", "192.0.2.12"
        bootstrap = p["options"]["--disaggregation-bootstrap-port"][0]
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "frontend"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "examples/llmd.py"),
                    "--out",
                    str(config),
                    "--host",
                    host,
                    "--port",
                    "30452",
                    "--internal-base",
                    "30460",
                    "--prefill",
                    f"http://{host}:{p['port']}",
                    "--decode",
                    f"http://{decoder}:{d['port']}",
                    "--bootstrap-port",
                    bootstrap,
                ],
                check=True,
            )
            services = json.loads((config / "compose.json").read_text())["services"]
            self.assertEqual(set(services), {"envoy", "epp", "sidecar"})
            for service in services.values():
                self.assertRegex(service["image"], r"@sha256:[0-9a-f]{64}$")
            self.assertEqual(
                services["sidecar"]["environment"]["SGLANG_BOOTSTRAP_PORT"],
                bootstrap,
            )
            envoy = json.loads((config / "envoy.json").read_text())["static_resources"]
            clusters = {c["name"]: c["load_assignment"] for c in envoy["clusters"]}
            for name, addr, port in (
                ("prefill_worker", host, p["port"]),
                ("decode_worker", decoder, d["port"]),
            ):
                upstream = clusters[name]["endpoints"][0]["lb_endpoints"][0]["endpoint"]
                self.assertEqual(
                    upstream["address"]["socket_address"],
                    {"address": addr, "port_value": port},
                )

    def test_documentation_links_and_shell_syntax(self):
        for path in pages():
            text = path.read_text()
            with self.subTest(page=path.relative_to(ROOT)):
                links = re.findall(r"\]\(([^)]+)\)", text)
                links += re.findall(r'(?:href|src|srcset)="([^"]+)"', text)
                for link in links:
                    url = urlsplit(link)
                    if url.scheme or url.netloc:
                        continue
                    target = path.parent / unquote(url.path) if url.path else path
                    self.assertTrue(target.exists(), link)
                    if url.fragment and target.suffix == ".md":
                        body = target.read_text()
                        headings = re.findall(r"^#+ (.+)$", body, re.MULTILINE)
                        anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                        anchors.update(re.findall(r'(?:id|name)="([^"]+)"', body))
                        self.assertIn(unquote(url.fragment), anchors, link)
                for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL):
                    # Two trailing backslashes parse but split the next option into a command.
                    self.assertNotIn("\\\\\n", block)
                    subprocess.run(["bash", "-n"], input=block, text=True, check=True)

    def test_language_switch(self):
        for path in pages():
            if path.name.endswith((".zh-CN.md", ".en.md")):
                continue
            translated = path.with_suffix(".zh-CN.md")
            with self.subTest(page=path.relative_to(ROOT)):
                self.assertIn(f"]({translated.name})", path.read_text())
                self.assertIn(f"]({path.name})", translated.read_text())
                self.assertNotRegex(path.read_text().replace("简体中文", ""), r"[\u4e00-\u9fff]")

    def test_quickstart_plans(self):
        from metainfer.plan import parser, resolve

        # Parse only literal preview arguments. Never execute shell commands from docs.
        examples = None
        for page in (
            "README.md",
            "README.zh-CN.md",
            "docs/getting-started/quickstart.md",
            "docs/getting-started/quickstart.zh-CN.md",
        ):
            text = (ROOT / page).read_text().replace("\\\n", "")
            lines = re.findall(r"^python3 -m metainfer (.*--dry-run)$", text, re.MULTILINE)
            commands = [shlex.split(line) for line in lines]
            with self.subTest(page=page):
                if examples is None:
                    examples = commands
                self.assertEqual(commands, examples)
                plans = [resolve(parser().parse_args(args)) for args in commands]
                self.assertEqual(
                    [(p["model"], p["role"]) for p in plans], [("hy4", "decode"), ("step5", "router")]
                )
                for plan in plans:
                    self.assertTrue(plan["argv"])
                    self.assertIsInstance(plan["env"], dict)

    def test_profile_documentation(self):
        from models import registry

        profiles = set(registry())
        for page in ("README.md", "README.zh-CN.md"):
            text = (ROOT / page).read_text()
            with self.subTest(page=page):
                names = re.findall(r"^\| [^|]+ \| `([a-z][a-z0-9-]*)` \|", text, re.MULTILINE)
                self.assertLessEqual(set(names), profiles)
                self.assertIn("--mode native --model-path /model", text)
        index = (ROOT / "docs/reference/optimizations.md").read_text()
        self.assertEqual(
            set(re.findall(r"\(\.\./\.\./models/\w+/profiles/([\w-]+)\.json\)", index)), profiles
        )
