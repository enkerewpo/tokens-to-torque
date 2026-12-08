#!/usr/bin/env python3
"""Check rendered HTML destinations and fragments without network requests."""
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = set()
        self.links = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])


def check(root):
    root = root.resolve()
    pages = {path.resolve(): Page(path.read_text()) for path in root.rglob("*.html")}
    if not pages:
        print(f"No rendered HTML found in {root.name}")
        return 1
    broken = set()
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc or not link:
                continue
            target = (root / unquote(url.path).lstrip("/") if url.path.startswith("/")
                      else path.parent / unquote(url.path)) if url.path else path
            if target.is_dir():
                target /= "index.html"
            target = target.resolve()
            if not target.exists() or (url.fragment and target in pages
                                      and unquote(url.fragment) not in pages[target].ids):
                broken.add((str(path.relative_to(root)), link))
    for path, link in sorted(broken):
        print(f"Broken link: {path} -> {link}")
    print(f"Checked {len(pages)} HTML pages; {len(broken)} broken local destinations or fragments")
    return int(bool(broken))


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1] if len(sys.argv) > 1 else "site_src/_site")))
