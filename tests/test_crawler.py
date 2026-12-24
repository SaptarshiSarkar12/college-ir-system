import fitz  # pymupdf
import trafilatura

from crawler import extract_links, same_domain
from indexer import InvertedIndex


def test_same_domain():
    assert same_domain("https://iiitdwd.ac.in/about")
    assert not same_domain("https://example.com/x")


def test_extract_links_filters_domain():
    html = '<a href="/about">a</a><a href="https://iiitdwd.ac.in/adm">b</a><a href="https://evil.com/x">c</a>'
    links = extract_links(html, "https://iiitdwd.ac.in/")
    assert "https://iiitdwd.ac.in/about" in links
    assert "https://iiitdwd.ac.in/adm" in links
    assert all("evil.com" not in l for l in links)


def test_html_and_pdf_extraction_feed_index(tmp_path):
    html = "<html><body><article><p>Machine learning syllabus and database indexing</p></article></body></html>"
    text = trafilatura.extract(html) or ""
    assert "Machine learning" in text

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "End semester examination schedule notice")
    pdf_bytes = doc.tobytes()
    doc2 = fitz.open(stream=pdf_bytes, filetype="pdf")
    pdf_text = "\n".join(p.get_text() for p in doc2)
    assert "examination" in pdf_text.lower()

    idx = InvertedIndex()
    idx.add_document("html_doc", text)
    idx.add_document("pdf_doc", pdf_text)
    assert idx.num_docs == 2
    assert idx.get_df("schedul") >= 1
