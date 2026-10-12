"""
Evaluation metrics for ranking quality and runtime resources.
Metrics:
- Recall@5, Recall@10
- MRR@10
- nDCG@10
- Latency (P50, P95 in ms)
- RAM / VRAM usage
"""

import math
import numpy as np
from typing import List, Dict, Any


def compute_recall_at_k(ranked_doc_ids: List[str], relevant_doc_ids: set, k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_k_docs = set(ranked_doc_ids[:k])
    hits = len(top_k_docs.intersection(relevant_doc_ids))
    return hits / len(relevant_doc_ids)


def compute_mrr_at_k(ranked_doc_ids: List[str], relevant_doc_ids: set, k: int) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(ranked_doc_ids: List[str], qrels_dict: Dict[str, int], k: int) -> float:
    """
    Computes nDCG@K using graded relevance scores from qrels_dict.
    """
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = qrels_dict.get(doc_id, 0)
        if rel > 0:
            dcg += rel / math.log2(rank + 1)

    # Ideal DCG
    ideal_rels = sorted(qrels_dict.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        if rel > 0:
            idcg += rel / math.log2(rank + 1)

    return (dcg / idcg) if idcg > 0.0 else 0.0


def evaluate_ranking(
    predictions: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, int]]
) -> Dict[str, float]:
    """
    Evaluates predictions across all queries.
    predictions: {query_id: [ranked_doc_id_1, ranked_doc_id_2, ...]}
    qrels: {query_id: {doc_id: relevance_score}}
    """
    recall_5_list = []
    recall_10_list = []
    mrr_10_list = []
    ndcg_10_list = []

    for qid, qrels_dict in qrels.items():
        if qid not in predictions:
            continue
        relevant_docs = {did for did, score in qrels_dict.items() if score > 0}
        if not relevant_docs:
            continue

        ranked_docs = predictions[qid]
        recall_5_list.append(compute_recall_at_k(ranked_docs, relevant_docs, k=5))
        recall_10_list.append(compute_recall_at_k(ranked_docs, relevant_docs, k=10))
        mrr_10_list.append(compute_mrr_at_k(ranked_docs, relevant_docs, k=10))
        ndcg_10_list.append(compute_ndcg_at_k(ranked_docs, qrels_dict, k=10))

    return {
        "recall@5": float(np.mean(recall_5_list)) if recall_5_list else 0.0,
        "recall@10": float(np.mean(recall_10_list)) if recall_10_list else 0.0,
        "mrr@10": float(np.mean(mrr_10_list)) if mrr_10_list else 0.0,
        "ndcg@10": float(np.mean(ndcg_10_list)) if ndcg_10_list else 0.0,
    }
