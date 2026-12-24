"""Okapi BM25 scoring engine with Coordination Match Factor and Title Boosting."""
import numpy as np
from indexer import InvertedIndex
from preprocess import clean_and_tokenize

def bm25_search(
    query: str,
    index: InvertedIndex,
    k1: float = 1.5,
    b: float = 0.75,
    title_boost: float = 2.5,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    qterms = clean_and_tokenize(query)
    if not qterms or index.num_docs == 0:
        return []

    unique_qterms = list(dict.fromkeys(qterms))
    N = index.num_docs
    avgdl = index.avg_doc_length() or 1.0

    candidates: set[str] = set()
    term_postings = {}
    for t in unique_qterms:
        postings = index.get_postings(t)
        if postings:
            term_postings[t] = postings
            candidates.update(postings.keys())

    if not candidates:
        return []

    doc_ids = sorted(candidates)
    doc_lens = np.array([index.doc_lengths[d] for d in doc_ids], dtype=np.float64)
    scores = np.zeros(len(doc_ids), dtype=np.float64)
    matched_term_counts = np.zeros(len(doc_ids), dtype=np.float64)

    norm = 1.0 - b + b * (doc_lens / avgdl)

    for term in unique_qterms:
        if term not in term_postings:
            continue
        postings = term_postings[term]
        n = index.get_df(term)
        idf = float(np.log(1.0 + (N - n + 0.5) / (n + 0.5)))
        tf = np.array([postings.get(d, 0) for d in doc_ids], dtype=np.float64)

        # Track coordination (number of distinct query terms present in document)
        matched_term_counts += (tf > 0).astype(np.float64)

        numer = tf * (k1 + 1.0)
        denom = tf + k1 * norm
        term_score = idf * (numer / denom)

        # Title/Doc-ID boost: If term exists in document title/identifier
        title_matches = np.array(
            [1.0 if term in clean_and_tokenize(d) else 0.0 for d in doc_ids],
            dtype=np.float64,
        )
        term_score += idf * title_matches * title_boost

        scores += term_score

    # Penalize documents that only match a fraction of multi-word queries
    coordination_factor = (matched_term_counts / len(unique_qterms)) ** 2
    scores *= coordination_factor

    ranked_idx = np.argsort(-scores, kind="stable")
    ranked = [(doc_ids[i], float(scores[i])) for i in ranked_idx if scores[i] > 0]

    if top_k is not None:
        ranked = ranked[:top_k]
    return ranked

class BM25Ranker:
    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75, title_boost: float = 2.5):
        self.index = index
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost

    def search(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        return bm25_search(query, self.index, k1=self.k1, b=self.b, title_boost=self.title_boost, top_k=top_k)