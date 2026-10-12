"""
BM25 Retriever to build the fixed candidate pool (Top-20 documents) for all rerankers.
Ensures strict fairness: all rerankers receive identical candidates.
"""

import re
import json
import os
from typing import Dict, List, Any
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, corpus: Dict[str, Dict[str, str]]):
        self.doc_ids = list(corpus.keys())
        self.corpus = corpus
        print("Tokenizing corpus for BM25 indexing...")
        tokenized_corpus = [
            tokenize(f"{corpus[did]['title']} {corpus[did]['text']}")
            for did in self.doc_ids
        ]
        print(f"Building BM25 index over {len(tokenized_corpus)} documents...")
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("BM25 index built successfully.")

    def retrieve_top_k(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        candidates = []
        for idx in top_indices:
            did = self.doc_ids[idx]
            candidates.append({
                "id": did,
                "score": float(scores[idx]),
                "title": self.corpus[did]["title"],
                "text": self.corpus[did]["text"],
            })
        return candidates


def generate_candidate_pool(
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    top_k: int = 20,
    cache_path: str = "results/bm25_top20_pool.json"
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Generates and caches the Top-20 candidate pool for each query.
    If already cached, loads directly from disk.
    """
    if os.path.exists(cache_path):
        print(f"Loading existing candidate pool from {cache_path}...")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    retriever = BM25Retriever(corpus)
    candidate_pool = {}
    print(f"Retrieving Top-{top_k} documents for {len(queries)} queries...")
    for qid, query_text in queries.items():
        candidates = retriever.retrieve_top_k(query_text, top_k=top_k)
        candidate_pool[qid] = candidates

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(candidate_pool, f, ensure_ascii=False, indent=2)
    print(f"Saved candidate pool to {cache_path}.")
    return candidate_pool
