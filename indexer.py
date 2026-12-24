"""In-memory inverted index: term -> {doc_id -> term frequency}."""

import json
import os
import pickle
from collections import Counter

from preprocess import clean_and_tokenize


class InvertedIndex:
    def __init__(self):
        # term -> {doc_id -> tf}
        self.index: dict[str, dict[str, int]] = {}
        # doc_id -> doc length (in tokens, after preprocessing)
        self.doc_lengths: dict[str, int] = {}
        # doc_id -> raw text (for snippets / display)
        self.documents: dict[str, str] = {}
        # term -> document frequency
        self.doc_freq: dict[str, int] = {}
        # doc_id -> original url
        self.urls: dict[str, str] = {}

    @property
    def num_docs(self) -> int:
        return len(self.documents)

    def add_document(self, doc_id: str, text: str, url: str = "") -> None:
        tokens = clean_and_tokenize(text)
        self.documents[doc_id] = text
        self.doc_lengths[doc_id] = len(tokens)
        self.urls[doc_id] = url
        counts = Counter(tokens)
        for term, tf in counts.items():
            self.index.setdefault(term, {})[doc_id] = tf
        self._recompute_df()

    def _recompute_df(self) -> None:
        self.doc_freq = {term: len(postings) for term, postings in self.index.items()}

    def get_postings(self, term: str) -> dict[str, int]:
        return self.index.get(term, {})

    def get_df(self, term: str) -> int:
        return self.doc_freq.get(term, 0)

    def avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def build_from_directory(self, directory: str) -> None:
        for fname in sorted(os.listdir(directory)):
            fpath = os.path.join(directory, fname)
            if os.path.isfile(fpath) and fname.endswith(".txt"):
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    url = ""
                    # Extract the URL if the crawler prepended it
                    if content.startswith("URL: "):
                        first_newline = content.find("\n")
                        if first_newline != -1:
                            url = content[5:first_newline].strip()
                            # Strip the URL header so it doesn't show in snippets
                            content = content[first_newline:].strip()

                    self.add_document(fname, content, url)

    # ---- persistence ----

    def save(self, path: str) -> None:
        payload = {
            "index": self.index,
            "doc_lengths": self.doc_lengths,
            "documents": self.documents,
            "doc_freq": self.doc_freq,
            "urls": self.urls,
        }
        if path.endswith(".json"):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        else:
            with open(path, "wb") as f:
                pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "InvertedIndex":
        obj = cls()
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            with open(path, "rb") as f:
                payload = pickle.load(f)

        obj.index = payload["index"]
        obj.doc_lengths = payload["doc_lengths"]
        obj.documents = payload["documents"]
        obj.doc_freq = payload.get("doc_freq", {t: len(p) for t, p in obj.index.items()})
        obj.urls = payload.get("urls", {})
        return obj