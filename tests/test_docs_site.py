"""Exercise staging and rendered links using only the standard library."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.build_docs import check_site, stage


class DocsSite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.site = self.root / "site"
        self.site.mkdir()

    def test_readme_badges_link_to_rendered_pages(self):
        (self.root / "README.md").write_text(
            '<a href="README.md">EN</a><a href="README.zh-CN.md#start">中文</a>'
            '<a href="LICENSE">License</a><a href="#local">Local</a>'
        )
        (self.root / "README.zh-CN.md").write_text("# 中文")
        (self.root / "LICENSE").write_text("text")
        with patch(
            "tools.build_docs.subprocess.check_output", return_value=b"README.md\0README.zh-CN.md\0LICENSE\0"
        ):
            stage(self.root, self.site)
        page = (self.site / "README.md").read_text()
        for href in ("index.html", "README.zh-CN.html#start", "source/LICENSE.txt", "#local"):
            self.assertIn(f'href="{href}"', page)

    def test_linked_dotfile_is_staged_under_a_visible_name(self):
        (self.root / "README.md").write_text("[hooks](.pre-commit-config.yaml)")
        (self.root / ".pre-commit-config.yaml").write_text("repos: []")
        with patch("tools.build_docs.subprocess.check_output", return_value=b"README.md\0"):
            with self.assertRaisesRegex(ValueError, "tracked regular file"):
                stage(self.root, self.site)
        with patch(
            "tools.build_docs.subprocess.check_output", return_value=b"README.md\0.pre-commit-config.yaml\0"
        ):
            stage(self.root, self.site)
        name = (self.site / "README.md").read_text().split("(")[1].rstrip(")")
        self.assertFalse(any(part.startswith(".") for part in Path(name).parts))
        self.assertEqual((self.site / name).read_text(), "repos: []")

    def test_missing_assets_anchors_and_external_paths(self):
        page = self.site / "index.html"
        (self.site / "guide.html").write_text('<h1 id="模型">Guide</h1>')
        (self.site / "asset.svg").touch()
        (self.root / "private").touch()
        page.write_text('<a href="guide.html#%E6%A8%A1%E5%9E%8B">Guide</a><img srcset="asset.svg 1x">')
        check_site(self.site)
        for link in (
            'href="guide.html#missing"',
            'src="../private"',
            'srcset="asset.svg 1x, missing.png 2x"',
        ):
            with self.subTest(attribute=link):
                page.write_text(f"<a {link}>broken</a>")
                with self.assertRaisesRegex(ValueError, "Broken local link"):
                    check_site(self.site)
