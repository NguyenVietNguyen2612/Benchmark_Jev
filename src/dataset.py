"""
Dataset loader for BEIR SciFact.
Reads from local datasets/scifact/ directory if present, otherwise falls back to Hugging Face.
SciFact provides:
- corpus: {doc_id: {"title": str, "text": str}}
- queries: {query_id: str}
- qrels: {query_id: {doc_id: relevance_score}}
"""

import os
import json
from typing import Dict, Tuple


def load_scifact_dataset(data_dir: str = "datasets/scifact") -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], Dict[str, Dict[str, int]]]:
    """
    Loads BEIR SciFact dataset from local files in datasets/scifact.
    Returns:
        corpus: Dict[doc_id, {"title": str, "text": str}]
        queries: Dict[query_id, str]
        qrels: Dict[query_id, Dict[doc_id, int]] (test relevance judgments)
    """
    corpus_file = os.path.join(data_dir, "corpus.jsonl")
    queries_file = os.path.join(data_dir, "queries.jsonl")
    qrels_file = os.path.join(data_dir, "qrels", "test.tsv")

    if os.path.exists(corpus_file) and os.path.exists(queries_file) and os.path.exists(qrels_file):
        print(f"Loading SciFact dataset from local directory: {data_dir}...")
        corpus = {}
        with open(corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                corpus[str(item["_id"])] = {
                    "title": item.get("title", ""),
                    "text": item.get("text", "")
                }

        all_queries = {}
        with open(queries_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                all_queries[str(item["_id"])] = item["text"]

        qrels = {}
        with open(qrels_file, "r", encoding="utf-8") as f:
            header = f.readline()  # header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    qid, doc_id, score = parts[0], parts[1], int(float(parts[2]))
                    if qid not in qrels:
                        qrels[qid] = {}
                    qrels[qid][doc_id] = score

        # Filter queries to test set queries that have relevance judgments
        test_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
        print(f"Loaded SciFact: {len(corpus)} documents, {len(test_queries)} test queries, {sum(len(v) for v in qrels.values())} relevance labels.")
        return corpus, test_queries, qrels

    # Fallback to datasets library
    from datasets import load_dataset
    print("Local files not found, loading from Hugging Face mteb/scifact...")
    ds_corpus = load_dataset("mteb/scifact", "corpus")["corpus"]
    corpus = {}
    for item in ds_corpus:
        corpus[str(item["_id"])] = {
            "title": item.get("title", "") or "",
            "text": item.get("text", "") or ""
        }

    ds_queries = load_dataset("mteb/scifact", "queries")["queries"]
    all_queries = {str(item["_id"]): item["text"] for item in ds_queries}

    ds_qrels = load_dataset("mteb/scifact", "default")["test"]
    qrels = {}
    for item in ds_qrels:
        qid = str(item["query-id"])
        doc_id = str(item["corpus-id"])
        score = int(item["score"])
        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][doc_id] = score

    test_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, test_queries, qrels
