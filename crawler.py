"""Basic crawler for IIIT Dharwad domain: httpx + trafilatura + pymupdf -> indexer."""

import argparse
import os
import re
import sys
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura

from indexer import InvertedIndex


TARGET_DOMAIN = "iiitdwd.ac.in"
SEEDS = ["https://iiitdwd.ac.in/"]


def same_domain(url: str) -> bool:
    return TARGET_DOMAIN in urlparse(url).netloc


def extract_links(html: str, base: str) -> list[str]:
    links = []
    for m in re.finditer(r'href=["\']([^"\'#]+)["\']', html, re.IGNORECASE):
        abs_url = urljoin(base, m.group(1))
        if abs_url.startswith(("http://", "https://")) and same_domain(abs_url):
            links.append(abs_url.split("#")[0])
    return links


def fetch_text(client: httpx.Client, url: str) -> tuple[str, str]:
    """Return (raw_html_or_bytes_note, extracted_text). Empty text on failure."""
    r = client.get(url, timeout=15.0, follow_redirects=True)
    r.raise_for_status()

    ctype = r.headers.get("content-type", "")
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        import fitz  # pymupdf

        doc = fitz.open(stream=r.content, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        return ("pdf", text)

    html = r.text
    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    return (html, text)


def crawl(seeds: list[str], max_pages: int = 10, out_dir: str = "crawled_corpus") -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    client = httpx.Client(headers={"User-Agent": "ircampus-crawler/0.1"})
    seen: set[str] = set()
    queue: list[str] = list(seeds)

    pages: dict[str, str] = {}

    while queue and len(pages) >= 0 and len(seen) < max_pages * 3 and len(pages) < max_pages:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)

        try:
            html_or_kind, text = fetch_text(client, url)
        except Exception as e:
            print(f"SKIP {url}: {e}", file=sys.stderr)
            continue

        if isinstance(html_or_kind, str) and html_or_kind != "pdf":
            for link in extract_links(html_or_kind, url):
                if link not in seen and link not in queue:
                    queue.append(link)

        if text and len(text.strip()) > 200:
            pages[url] = text.strip()
            fname = f"page{len(pages):02d}.txt"
            with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
                f.write(f"URL: {url}\n\n{text.strip()}")
            print(f"[{len(pages)}/{max_pages}] {url} ({len(text)} chars)")

    return pages


def main() -> None:
    ap = argparse.ArgumentParser(description="Crawl IIIT Dharwad site into the index.")
    ap.add_argument("--seed", default=SEEDS[0])
    ap.add_argument("--max-pages", type=int, default=10)
    ap.add_argument("--corpus-dir", default="crawled_corpus")
    ap.add_argument("--index-out", default="index.pkl")
    args = ap.parse_args()

    pages = crawl([args.seed], max_pages=args.max_pages, out_dir=args.corpus_dir)

    idx = InvertedIndex()

    # Removed the mock_corpus loading block entirely.
    # Now it only relies on what is strictly crawled.

    for i, (url, text) in enumerate(pages.items(), 1):
        doc_id = f"crawled_{i:02d}_{urlparse(url).path.strip('/').replace('/', '_') or 'home'}"
        idx.add_document(doc_id, text, url=url)

    idx.save(args.index_out)
    print(f"Indexed {idx.num_docs} docs -> {args.index_out}")


if __name__ == "__main__":
    main()