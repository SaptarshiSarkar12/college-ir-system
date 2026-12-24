# IIIT Dharwad Campus Search (IR Engine)

## Architecture Overview
- `preprocess.py`: lowercase, punctuation strip, stopword removal, Porter stemming.
- `indexer.py`: in-memory inverted index (`term -> {doc_id: tf}`), DF stats, JSON/pickle persistence.
- `ranker.py`: Okapi BM25 from scratch with numpy vectorization over candidate posting lists.
- `main.py` + `index.html`: FastAPI `GET /search?q=...` returning BM25-ranked JSON; single-file UI served statically.
- `crawler.py`: httpx fetcher, trafilatura HTML extraction, pymupdf PDF extraction, feeds `indexer.py`.

## Local Setup
- Install uv: `curl -LsSf astral.sh/uv/install.sh | sh`
- Sync deps: `uv sync`
- Run all tests: `uv run pytest -v`
- Index persists to `index.pkl` (JSON also supported via `InvertedIndex.save/load`).

## How to Run the Crawler/API
- Crawl 10 pages and rebuild index: `uv run python crawler.py --max-pages 10 --index-out index.pkl`
- Start API: `uv run uvicorn main:app --host 127.0.0.1 --port 8000`
- Search: `curl "http://127.0.0.1:8000/search?q=machine%20learning"`
- Open UI: `http://127.0.0.1:8000/` | Health: `http://127.0.0.1:8000/health`
