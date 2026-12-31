"""Build an offline, versioned Material site from tracked documentation and code links."""

import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?")
LINK = re.compile(r"(?<=\]\()([^)]+)(?=\))")
HTML_LINK = re.compile(r'(?<=<a href=")[^"]+(?=")')
ASSETS = {".svg", ".png"}
MARKER = ".metainfer-site"


def stage(root, target):
    data = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    tracked = {root / name for name in data.decode().split("\0") if name}
    sources = {
        p
        for p in tracked
        if (
            p.suffix == ".md"
            and (
                p.parent == root
                or p.relative_to(root).parts[0] in {"docs", "benchmarks"}
                or (p.relative_to(root).parts[0] in {"models", "kernels"} and "optimizations" not in p.parts)
            )
        )
        or (p.suffix in ASSETS and p.parent == root / "docs/assets")
    }

    def checked(path):
        if path not in tracked or not path.is_file() or path.resolve() != path:
            raise ValueError(f"Expected a tracked regular file: {path}")
        return path

    def link(match, page):
        raw = match.group(0)
        url = urlsplit(raw)
        if url.scheme or url.netloc or not url.path:
            return raw
        source = Path(os.path.abspath(page.parent / unquote(url.path)))
        if source in sources:
            # MkDocs leaves raw HTML anchors in README badges untouched.
            if match.re is HTML_LINK and source.suffix == ".md":
                name = "index.html" if source.name == "README.md" else source.stem + ".html"
                return url._replace(path=str(Path(url.path).with_name(name))).geturl()
            return raw
        # The static site has no repository URL. Make linked source readable offline.
        name = source.relative_to(root)
        if source.is_dir():
            children = sorted({p.relative_to(source).parts[0] for p in tracked if p.is_relative_to(source)})
            if not children or source.resolve() != source:
                raise ValueError(f"Directory link has no tracked contents: {name}")
            text = "\n".join([f"{name}/", "", *children]) + "\n"
            name = name / "contents"
        else:
            text = checked(source).read_text(encoding="utf-8")
        # MkDocs excludes hidden paths, including a linked .pre-commit-config.yaml.
        name = Path(*(f"file-{part}" if part.startswith(".") else part for part in name.parts))
        output = Path("source") / f"{name}.txt"
        if (target / output).exists() and (target / output).read_text(encoding="utf-8") != text:
            raise ValueError(f"Conflicting source links at {output}")
        (target / output).parent.mkdir(parents=True, exist_ok=True)
        (target / output).write_text(text, encoding="utf-8")
        return os.path.relpath(output, page.parent.relative_to(root))

    for page in sorted(sources):
        checked(page)
        out = target / page.relative_to(root)
        out.parent.mkdir(parents=True, exist_ok=True)
        if page.suffix == ".md":
            text = LINK.sub(lambda m: link(m, page), page.read_text(encoding="utf-8"))
            text = HTML_LINK.sub(lambda m: link(m, page), text)
            if (
                page.name.endswith(".en.md")
                or page.parent == root / "docs"
                and page.stem
                not in {
                    "README",
                    "README.zh-CN",
                    "migration",
                    "migration.zh-CN",
                }
            ):
                text = "---\nsearch:\n  exclude: true\n---\n" + text
            out.write_text(text, encoding="utf-8")
        else:
            shutil.copyfile(page, out)


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchors = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if not value:
                continue
            if key == "id" or (tag == "a" and key == "name"):
                self.anchors.add(value)
            if key in ("href", "src"):
                self.links.append(value)
            elif key == "srcset" and not value.startswith("data:"):
                self.links.extend(item.split()[0] for item in value.split(",") if item.strip())


def check_site(site):
    site = site.resolve()
    pages = {}
    for path in site.rglob("*.html"):
        parser = PageLinks()
        parser.feed(path.read_text(encoding="utf-8"))
        parser.close()
        pages[path] = parser
    count = 0
    for path, page in pages.items():
        for raw in page.links:
            url = urlsplit(raw)
            if url.scheme or url.netloc:
                continue
            count += 1
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= "index.html"
            bad_anchor = (
                target in pages and url.fragment and unquote(url.fragment) not in pages[target].anchors
            )
            if not target.is_relative_to(site) or not target.is_file() or bad_anchor:
                raise ValueError(f"Broken local link in {path.relative_to(site)}: {raw}")
    print(f"Checked {count} local links in {len(pages)} rendered pages")


def build(root, output):
    version = (root / "VERSION").read_text().strip()
    if not VERSION.fullmatch(version):
        raise ValueError("Invalid VERSION")
    if output.is_symlink():
        raise ValueError("Refusing a linked site root")
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()) and not (output / MARKER).is_file():
        raise ValueError(f"Choose an empty destination or an existing Meta-Infer site: {output}")
    for child in output.iterdir():
        if child.is_symlink():
            raise ValueError(f"Refusing a linked site entry: {child}")
    previous = output / version
    if previous.exists() and not (previous / MARKER).is_file():
        raise ValueError("Version directory contains unrelated files")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        docs = work / "docs"
        stage(root, docs)
        config = work / "mkdocs.yml"
        shutil.copyfile(root / "mkdocs.yml", config)
        subprocess.run([sys.executable, "-m", "mkdocs", "build", "-f", str(config)], check=True)
        site = work / "site"
        index = json.loads((site / "search/search_index.json").read_text(encoding="utf-8"))
        if not index["docs"] or not (site / "index.html").is_file():
            raise ValueError("Empty documentation site or search index")
        # The default 404 uses root-relative assets, outside this version.
        error_page = site / "404.html"
        if error_page.exists():
            html = error_page.read_text(encoding="utf-8")
            html = re.sub(r'\b(href|src)="/(?!/)', r'\1="./', html)
            error_page.write_text(html, encoding="utf-8")
        for page in site.rglob("*.zh-CN.html"):
            html = page.read_text(encoding="utf-8")
            page.write_text(html.replace('<html lang="en"', '<html lang="zh-CN"', 1), encoding="utf-8")
        check_site(site)
        (site / MARKER).touch()
        if previous.exists():
            previous.rename(work / "old")
        try:
            site.rename(previous)
        except OSError:
            if (work / "old").exists():
                (work / "old").rename(previous)
            raise
    (output / MARKER).touch()
    others = sorted(
        p.name
        for p in output.iterdir()
        if VERSION.fullmatch(p.name) and p != previous and (p / MARKER).is_file()
    )
    versions = [{"version": v, "title": v, "aliases": []} for v in [version, *others]]
    (output / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    (output / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Meta-Infer</title>'
        f'<meta http-equiv="refresh" content="0; url=./{version}/">'
        f'<a href="./{version}/">Meta-Infer {version}</a></html>\n'
    )
    print(f"Built {output / version} with {len(index['docs'])} search entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "site")
    try:
        build(ROOT, parser.parse_args().output_dir.absolute())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"docs: {exc}")
