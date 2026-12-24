"""FastAPI front-end for the campus BM25 search engine."""

import os
import logging

from fastapi import FastAPI
from fastapi.responses import FileResponse

from indexer import InvertedIndex
from ranker import BM25Ranker


INDEX_PATH = os.environ.get("INDEX_PATH", "index.pkl")
# Changed the fallback from mock_corpus to crawled_corpus for production readiness
CORPUS_DIR = os.environ.get("CORPUS_DIR", "crawled_corpus")


app = FastAPI(title="IIIT Dharwad Campus Search")


def _load_or_build() -> tuple[InvertedIndex, BM25Ranker]:
    if os.path.exists(INDEX_PATH):
        idx = InvertedIndex.load(INDEX_PATH)
        logging.info(f"Loaded existing index from {INDEX_PATH}")
    else:
        logging.warning(f"Index {INDEX_PATH} not found. Attempting to build from {CORPUS_DIR}...")
        idx = InvertedIndex()
        if os.path.isdir(CORPUS_DIR):
            idx.build_from_directory(CORPUS_DIR)
        else:
            logging.error(f"Corpus directory {CORPUS_DIR} missing! Start the crawler first.")
        idx.save(INDEX_PATH)
    return idx, BM25Ranker(idx)


index, ranker = _load_or_build()


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/search")
def search(q: str = "", top_k: int = 10):
    ranked = ranker.search(q, top_k=top_k)
    results = [
        {
            "doc_id": doc_id,
            "score": score,
            "snippet": index.documents.get(doc_id, "")[:300],
            "url": index.urls.get(doc_id, "")
        }
        for doc_id, score in ranked
    ]
    return {"query": q, "results": results}


@app.get("/health")
def health():
    return {"status": "ok", "num_docs": index.num_docs}