"""Comprehensive Evaluation Suite for Campus Information Retrieval Engine (Unit 4 Benchmark)."""
import os
import math
import numpy as np
from indexer import InvertedIndex
from ranker import BM25Ranker

# Ground truth curated directly from crawled_corpus content.
# Graded Relevance Scale: 3 = Direct Answer, 2 = Highly Relevant, 1 = Partially Relevant, 0 = Irrelevant
GROUND_TRUTH = {
    "academic calendar 2026": {
        "graded": {
            "crawled_34_docs_Final_Academic_Calendar_2026-27_Higher_Semester.pdf": 3,
            "crawled_35_docs_1st_Semester_and_2nd_semester_Academical_Calendar_2026-27.pdf": 3,
            "crawled_56_docs_1st_Semester_Academical_Calendar_AY_2026-27.pdf": 3,
            "crawled_08_academics_programmes": 1,
        },
        "binary": {
            "crawled_34_docs_Final_Academic_Calendar_2026-27_Higher_Semester.pdf",
            "crawled_35_docs_1st_Semester_and_2nd_semester_Academical_Calendar_2026-27.pdf",
            "crawled_56_docs_1st_Semester_Academical_Calendar_AY_2026-27.pdf",
        }
    },
    "director message prof mahadeva prasanna": {
        "graded": {
            "crawled_13_director": 3,
            "crawled_01_home": 1,
            "crawled_12_about": 1,
        },
        "binary": {"crawled_13_director"}
    },
    "btech physical reporting josaa csab counselling": {
        "graded": {
            "crawled_07_docs_Physical_reporting_2026.pdf": 3,
            "crawled_09_admission": 2,
            "crawled_14_admission_btech": 2,
        },
        "binary": {
            "crawled_07_docs_Physical_reporting_2026.pdf",
            "crawled_09_admission",
            "crawled_14_admission_btech",
        }
    },
    "placement statistics highest package ctc": {
        "graded": {
            "crawled_31_placements": 3,
            "crawled_01_home": 2,
            "crawled_32_alumni-testimonials": 1,
        },
        "binary": {"crawled_31_placements", "crawled_01_home"}
    },
    "bus regular basis tender hiring vehicle": {
        "graded": {
            "crawled_26_docs_Tender-Hiring_vehicles_on_need_basis_and_buses_on_regular_basis_at_IIIT_Dharwad.pdf": 3,
            "crawled_28_tenders": 2,
            "crawled_23_docs_GeM-Bidding-9743692.pdf": 1,
        },
        "binary": {
            "crawled_26_docs_Tender-Hiring_vehicles_on_need_basis_and_buses_on_regular_basis_at_IIIT_Dharwad.pdf",
            "crawled_28_tenders",
        }
    },
    "mtech data science ai for bsc bca": {
        "graded": {
            "crawled_50_mtech-for-bsc-and-bca": 3,
            "crawled_55_academics_ai-and-computing": 2,
            "crawled_08_academics_programmes": 1,
        },
        "binary": {
            "crawled_50_mtech-for-bsc-and-bca",
            "crawled_55_academics_ai-and-computing",
        }
    },
    "80g income tax donation exemption certificate": {
        "graded": {
            "crawled_16_docs_80G_website_approval.pdf": 3,
            "crawled_12_about": 1,
        },
        "binary": {"crawled_16_docs_80G_website_approval.pdf"}
    },
    "right to information rti act disclosure": {
        "graded": {
            "crawled_02_RTI": 3,
            "crawled_45_RTI_rti-disclosure": 3,
        },
        "binary": {"crawled_02_RTI", "crawled_45_RTI_rti-disclosure"}
    },
    "central library amenities facilities books": {
        "graded": {
            "crawled_10_amenities": 3,
            "crawled_01_home": 1,
        },
        "binary": {"crawled_10_amenities"}
    },
    "obc sc st scholarship fee refund": {
        "graded": {
            "crawled_11_scholarship": 3,
            "crawled_62_docs_OBC-EBC-DNT_Scholarship_2026-27.pdf": 3,
            "crawled_64_docs_SC_Scholarship_2026-27.pdf": 3,
            "crawled_65_docs_NSP_ST_category_2026-27.pdf": 3,
            "crawled_51_refund-policy": 2,
            "crawled_67_docs_Fee-Refund.pdf": 2,
        },
        "binary": {
            "crawled_11_scholarship",
            "crawled_62_docs_OBC-EBC-DNT_Scholarship_2026-27.pdf",
            "crawled_64_docs_SC_Scholarship_2026-27.pdf",
            "crawled_65_docs_NSP_ST_category_2026-27.pdf",
            "crawled_51_refund-policy",
            "crawled_67_docs_Fee-Refund.pdf",
        }
    },
}

def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / k

def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / len(relevant)

def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            hits += 1
            sum_precisions += hits / i
    return sum_precisions / len(relevant)

def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: list[str], graded_rel: dict[str, int], k: int = 5) -> float:
    retrieved_k = retrieved[:k]
    dcg = 0.0
    for i, doc in enumerate(retrieved_k, start=1):
        rel = graded_rel.get(doc, 0)
        dcg += (2**rel - 1) / math.log2(i + 1)

    ideal_rels = sorted(graded_rel.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(i + 1) for i, rel in enumerate(ideal_rels, start=1))

    return (dcg / idcg) if idcg > 0.0 else 0.0

def run_evaluation(index_path: str = "index.pkl"):
    if not os.path.exists(index_path):
        print(f"Error: {index_path} not found. Build the index first.")
        return

    index = InvertedIndex.load(index_path)
    ranker = BM25Ranker(index)

    p5_list, r5_list, ap_list, rr_list, ndcg5_list = [], [], [], [], []

    print("\n" + "=" * 80)
    print(f"{'QUERY':<42} | {'P@5':<5} | {'R@5':<5} | {'AP':<5} | {'RR':<5} | {'NDCG@5':<6}")
    print("=" * 80)

    for query, ground_truth in GROUND_TRUTH.items():
        results = ranker.search(query, top_k=10)
        retrieved_ids = [doc_id for doc_id, _ in results]

        binary_rel = ground_truth["binary"]
        graded_rel = ground_truth["graded"]

        p5 = precision_at_k(retrieved_ids, binary_rel, k=5)
        r5 = recall_at_k(retrieved_ids, binary_rel, k=5)
        ap = average_precision(retrieved_ids, binary_rel)
        rr = reciprocal_rank(retrieved_ids, binary_rel)
        ndcg5 = ndcg_at_k(retrieved_ids, graded_rel, k=5)

        p5_list.append(p5)
        r5_list.append(r5)
        ap_list.append(ap)
        rr_list.append(rr)
        ndcg5_list.append(ndcg5)

        print(f"{query[:40]:<42} | {p5:.3f} | {r5:.3f} | {ap:.3f} | {rr:.3f} | {ndcg5:.3f}")

    print("-" * 80)
    print(f"{'MEAN SYSTEM BENCHMARK':<42} | {np.mean(p5_list):.3f} | {np.mean(r5_list):.3f} | {np.mean(ap_list):.3f} | {np.mean(rr_list):.3f} | {np.mean(ndcg5_list):.3f}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_evaluation()