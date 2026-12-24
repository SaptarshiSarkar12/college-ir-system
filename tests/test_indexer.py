import os

from indexer import InvertedIndex


def test_index_mock_corpus():
    idx = InvertedIndex()
    idx.build_from_directory("mock_corpus")
    assert idx.num_docs == 5, f"expected 5 docs, got {idx.num_docs}"

    # 'algorithm' is the Porter stem of 'algorithms'/'algorithm'.
    # It appears in doc1, doc3, doc5. Check posting correctness.
    postings = idx.get_postings("algorithm")
    assert len(postings) >= 1, "expected 'algorithm' in index"
    for doc_id, tf in postings.items():
        assert isinstance(tf, int) and tf >= 1
        assert doc_id in idx.documents

    # DF must equal number of docs containing the term.
    assert idx.get_df("algorithm") == len(postings)

    # 'quizzes' -> stem 'quizz' only in doc2; verify exact doc + frequency.
    qpost = idx.get_postings("quizz")
    assert "doc2_dbms_syllabus.txt" in qpost, f"got {qpost}"
    assert qpost["doc2_dbms_syllabus.txt"] == 1

    # Persistence round-trip (pickle + json).
    idx.save("/tmp/opencode/test_index.pkl")
    idx2 = InvertedIndex.load("/tmp/opencode/test_index.pkl")
    assert idx2.get_postings("algorithm") == postings
    assert idx2.doc_lengths == idx.doc_lengths

    idx.save("/tmp/opencode/test_index.json")
    idx3 = InvertedIndex.load("/tmp/opencode/test_index.json")
    assert idx3.get_postings("algorithm") == postings
    assert os.path.exists("/tmp/opencode/test_index.json")
