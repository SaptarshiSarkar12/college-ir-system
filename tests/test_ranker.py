from indexer import InvertedIndex
from ranker import BM25Ranker, bm25_search


def _mock_index() -> InvertedIndex:
    idx = InvertedIndex()
    idx.build_from_directory("mock_corpus")
    return idx


def test_bm25_most_relevant_first():
    idx = _mock_index()
    results = bm25_search("neural networks gradient descent", idx)
    assert len(results) >= 1
    top_doc, top_score = results[0]
    assert isinstance(top_score, float)
    assert top_score > 0
    # ML syllabus doc should win for ML-flavored query.
    assert top_doc == "doc3_ml_syllabus.txt", f"got {results}"
    # Scores strictly non-increasing.
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_bm25_dbms_query():
    idx = _mock_index()
    ranker = BM25Ranker(idx)
    results = ranker.search("SQL normalization transactions")
    assert results[0][0] == "doc2_dbms_syllabus.txt", f"got {results}"
    assert isinstance(results[0][1], float)
