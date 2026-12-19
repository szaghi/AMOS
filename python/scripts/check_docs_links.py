#!/usr/bin/env python3
"""Audit every internal href, #anchor, image, video, and dark-twin asset in docs/.vitepress/dist/."""

from __future__ import annotations

import argparse
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIST = REPO_ROOT / "docs" / ".vitepress" / "dist"
SITE_BASE = "/AMOS/"
EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "tel:", "javascript:", "data:")


class _PageCollector(HTMLParser):
    """Collect element IDs, internal anchor hrefs, and media asset sources from one HTML file."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.media_srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: v for k, v in attrs if v is not None}
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
        elem_name = attr_map.get("name")
        if tag == "a" and elem_name:
            self.ids.add(elem_name)

        if tag == "a" and "href" in attr_map:
            self.hrefs.append(attr_map["href"])
        elif tag in {"img", "source"} and "src" in attr_map:
            self.media_srcs.append(attr_map["src"])
        elif tag == "video":
            if "src" in attr_map:
                self.media_srcs.append(attr_map["src"])
            if "poster" in attr_map:
                self.media_srcs.append(attr_map["poster"])


def _strip_base(raw_path: str, html_file: Path, dist_dir: Path, base_prefix: str) -> Path | None:
    """Resolve an internal URL path (without query/fragment) into a candidate Path inside dist_dir."""
    clean = unquote(raw_path.split("?", 1)[0]).strip()
    if not clean:
        return html_file
    if clean.startswith(base_prefix):
        rel = clean[len(base_prefix) :]
        base_anchor = dist_dir
    elif clean.startswith("/"):
        rel = clean.lstrip("/")
        base_anchor = dist_dir
    else:
        rel = clean
        base_anchor = html_file.parent

    cand = (base_anchor / rel).resolve()
    try:
        cand.relative_to(dist_dir.resolve())
    except ValueError:
        return None
    return cand


def _resolve_page_target(cand: Path) -> Path | None:
    """Map a candidate link path to an actual HTML/file target on disk."""
    if cand.is_file():
        return cand
    if cand.is_dir():
        idx = cand / "index.html"
        if idx.is_file():
            return idx
    html_cand = Path(f"{cand}.html")
    if html_cand.is_file():
        return html_cand
    idx_sub = cand / "index.html"
    if idx_sub.is_file():
        return idx_sub
    return None


def audit_dist_tree(dist_dir: Path = DEFAULT_DIST, base_prefix: str = SITE_BASE) -> tuple[int, int, list[str]]:
    """Audit all HTML files under dist_dir; return (page_count, checked_refs, errors)."""
    root = dist_dir.resolve()
    if not root.is_dir():
        return 0, 0, [f"Built VitePress directory does not exist: {root}"]

    html_files = sorted(p for p in root.rglob("*.html") if p.name != "404.html")
    if not html_files:
        return 0, 0, [f"No HTML pages found under {root}"]

    parsed_pages: dict[Path, _PageCollector] = {}
    for hf in html_files:
        parser = _PageCollector()
        parser.feed(hf.read_text(encoding="utf-8"))
        parsed_pages[hf] = parser

    # Include 404.html in ID lookup if anything links to it
    p404 = root / "404.html"
    if p404.is_file():
        parser_404 = _PageCollector()
        parser_404.feed(p404.read_text(encoding="utf-8"))
        parsed_pages[p404] = parser_404

    errors: list[str] = []
    checked = 0

    for hf, col in parsed_pages.items():
        if hf.name == "404.html":
            continue
        rel_page = hf.relative_to(root)

        for raw_href in col.hrefs:
            href = raw_href.strip()
            if not href or href.startswith(EXTERNAL_SCHEMES):
                continue
            checked += 1
            path_part, sep, frag = href.partition("#")
            if not path_part:
                target = hf
            else:
                cand = _strip_base(path_part, hf, root, base_prefix)
                if cand is None:
                    errors.append(f"{rel_page}: href {raw_href!r} escapes dist root")
                    continue
                target = _resolve_page_target(cand)
                if target is None:
                    errors.append(f"{rel_page}: broken internal link {raw_href!r}")
                    continue

            if sep and frag:
                want_id = unquote(frag)
                target_col = parsed_pages.get(target)
                if target_col is not None and want_id not in target_col.ids:
                    errors.append(f"{rel_page}: missing anchor #{want_id} in {target.relative_to(root)}")

        for raw_src in col.media_srcs:
            src = raw_src.strip()
            if not src or src.startswith(EXTERNAL_SCHEMES):
                continue
            checked += 1
            cand = _strip_base(src.split("#", 1)[0], hf, root, base_prefix)
            if cand is None or not cand.is_file() or cand.stat().st_size == 0:
                errors.append(f"{rel_page}: missing or empty media asset {raw_src!r}")
                continue

            # Enforce dark-mode twin whenever a *-light.<ext> figure/icon/cast is embedded
            if cand.stem.endswith("-light"):
                dark_twin = cand.with_name(f"{cand.stem[:-6]}-dark{cand.suffix}")
                if not dark_twin.is_file() or dark_twin.stat().st_size == 0:
                    errors.append(f"{rel_page}: missing dark-theme twin {dark_twin.relative_to(root)}")

    return len(html_files), checked, errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for auditing compiled VitePress HTML links and media assets."""
    parser = argparse.ArgumentParser(description="Audit internal links, anchors, and media in VitePress dist/.")
    parser.add_argument("--dist", type=Path, default=DEFAULT_DIST, help="Path to docs/.vitepress/dist.")
    parser.add_argument("--base", type=str, default=SITE_BASE, help="Configured VitePress base URL prefix.")
    args = parser.parse_args(argv)

    n_pages, n_refs, errors = audit_dist_tree(args.dist, base_prefix=args.base)
    if errors:
        for err in errors[:30]:
            print(f"check_docs_links: FAIL: {err}", file=sys.stderr)
        print(
            f"check_docs_links: {len(errors)} broken link/asset error(s) across {n_pages} HTML pages", file=sys.stderr
        )
        return 1

    print(f"check_docs_links: ok ({n_pages} HTML pages, {n_refs} internal links/assets/twins verified, 0 broken)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
