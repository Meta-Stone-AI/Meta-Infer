"""Check the bytes sent to BuildKit without Docker, network access or a Git index."""

from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from tools import build_context as context


def put(path, text="fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class BuildContext(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        parent = Path(tmp.name).resolve()
        self.root = parent / "archive"
        self.work = parent / "linked-tmp"
        (parent / "scratch").mkdir()
        self.work.symlink_to(parent / "scratch", target_is_directory=True)
        self.preview = self.work / "step5-upstream/python/sglang"
        self.files = {
            context.MANIFEST,
            "VERSION",
            ".dockerignore",
            "docker/Dockerfile.base",
            "docker/Dockerfile.full",
            "tools/install.py",
            "models/step5/source/Dockerfile",
            "models/step5/files.json",
            "models/step5/source/patches.json",
            "models/step5/profiles/step5.json",
            "models/glm53_flash/fp8/manifest.json",
            "patches/example with spaces.patch",
            "kernels/op.cu",
        }
        for name in self.files:
            put(self.root / name)
        put(self.root / context.MANIFEST, "".join(n + "\n" for n in sorted(self.files)))
        put(parent / "cached.tar.gz", "cached")
        (self.root / "hpc.tar.gz").symlink_to(parent / "cached.tar.gz")
        put(self.root / ".release/receipt.json", "stale")
        put(self.work / ".release/receipt.json", "fresh")
        package = "sgl-workspace/sglang/python/sglang/"
        put(self.root / "models/step5/files.json", json.dumps({package + "source.py": "digest"}))
        put(self.root / "models/step5/source/patches.json", "{}")
        put(self.preview / "actual.py", "verified preview")
        (self.preview / "source.py").symlink_to("actual.py")
        put(self.preview / "extra.py")
        for extra in (
            "models/.env.local",
            "models/step5/leak.py",
            "models/weights.safetensors",
            "tools/random.py",
            "kernels/op.pt",
            "models/step5/profiles/not_a_profile.json",
            "models/glm53_flash/fp8/extra.patch",
        ):
            put(self.root / extra, "untracked")

    def files_in(self, stage):
        stream = BytesIO()
        context.archive(self.root, stage, self.work, stream)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as tar:
            self.assertTrue(all(member.isfile() for member in tar))
            return {name: tar.extractfile(name).read() for name in tar.getnames()}

    def test_first_block_identifies_a_tar_stream(self):
        for stage in context.STAGES:
            with self.subTest(stage=stage):
                stream = BytesIO()
                context.archive(self.root, stage, self.work, stream)
                header = tarfile.TarInfo.frombuf(stream.getvalue()[:512], "utf-8", "strict")
                self.assertEqual(header.name, ".dockerignore")
                self.assertTrue(header.isfile())
                self.assertEqual(header.mtime, 0)

    def test_git_free_package(self):
        with patch.object(context, "tracked", side_effect=AssertionError("Git invoked")):
            base, full, step = (self.files_in(stage) for stage in ("base", "full", "step5"))
        for files in (base, full, step):
            self.assertNotIn(b"untracked", files.values())
            self.assertIn("tools/install.py", files)
        self.assertIn("VERSION", base)
        self.assertEqual(base["hpc.tar.gz"], b"cached")
        self.assertIn("patches/example with spaces.patch", base)
        self.assertEqual(base[".release/receipt.json"], b"fresh")
        self.assertIn("docker/Dockerfile.full", full)
        self.assertIn("models/glm53_flash/fp8/manifest.json", full)
        self.assertNotIn("models/step5/files.json", full)
        self.assertNotIn("hpc.tar.gz", full)
        self.assertIn("models/step5/source/Dockerfile", step)
        self.assertEqual(step["step5-upstream/python/sglang/source.py"], b"verified preview")
        self.assertNotIn("step5-upstream/python/sglang/extra.py", step)

    def test_index_and_manifest_must_agree(self):
        (self.root / ".git").touch()
        staged = sorted(self.files | {"tools/random.py"})
        with patch.object(context, "tracked", return_value=staged):
            with self.assertRaisesRegex(ValueError, "build inputs changed"):
                self.files_in("base")
            context.inputs(self.root, write=True)
            self.assertIn("tools/random.py", self.files_in("base"))

    def test_disallowed_files_even_if_listed(self):
        for name in (
            "models/.env.local",
            "models/.env.py",
            "models/weights.safetensors",
            "kernels/op.pt",
            "tools/../VERSION",
            "models/checkpoint.pth",
        ):
            with self.subTest(name=name):
                put(self.root / context.MANIFEST, "".join(n + "\n" for n in sorted(self.files | {name})))
                with self.assertRaises(ValueError):
                    self.files_in("base")

    def test_external_symlinks_rejected(self):
        for path, stage in ((self.preview / "source.py", "step5"), (self.root / "kernels/op.cu", "base")):
            with self.subTest(stage=stage):
                path.unlink()
                path.symlink_to(self.root / "models/.env.local")
                with self.assertRaises(ValueError):
                    self.files_in(stage)
