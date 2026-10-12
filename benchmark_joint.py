"""
Joint / Listwise Benchmark pipeline for RAG Rerankers on BEIR SciFact dataset.
Evaluates Top-K candidates inside a single unified prompt/context in 1 forward pass.

Supported models:
- Kev: Combines all Top-K candidate documents into 1 state, asks K questions simultaneously in 1 pass.
- BGE: Evaluates all Top-K candidate pairs simultaneously in 1 batched forward pass.
- BM25: Raw keyword rank baseline on the same Top-K pool.
"""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import json
import argparse
import psutil
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Dict, List, Any

from src.dataset import load_scifact_dataset
from src.bm25 import generate_candidate_pool
from src.metrics import evaluate_ranking

from adapters.kev_adapter import KevRerankerAdapter
from adapters.bge_adapter import BGERerankerAdapter


def get_current_ram_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def get_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def run_joint_benchmark_for_model(
    model_key: str,
    adapter,
    candidate_pool: Dict[str, List[Dict[str, Any]]],
    queries: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    query_subset: List[str],
    top_k: int = 20
) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"Starting Joint Benchmark for: {model_key} (Top-{top_k} in 1 pass)")
    print(f"=======================================================")

    ram_before = get_current_ram_mb()

    # Model Loading
    if adapter is not None:
        print(f"Loading model {model_key}...")
        load_time_sec = adapter.load_model()
        param_count = adapter.get_model_parameters()
        model_size_mb = adapter.get_model_size_mb()
        print(f"Loaded {model_key} in {load_time_sec:.2f}s | Params: {param_count:,} | Size: {model_size_mb:.1f} MB")
    else:
        # BM25 baseline
        load_time_sec = 0.0
        param_count = 0
        model_size_mb = 0.0

    ram_after_load = get_current_ram_mb()
    ram_usage_mb = max(0.0, ram_after_load - ram_before)

    # Warmup
    if adapter is not None and query_subset:
        warmup_qid = query_subset[0]
        warmup_query = queries[warmup_qid]
        warmup_cands = candidate_pool[warmup_qid][:min(top_k, 5)]
        print(f"Warming up {model_key} on 1 joint query...")
        try:
            adapter.predict_joint(warmup_query, warmup_cands)
        except Exception as e:
            print(f"Warmup warning: {e}")

    # Inference & Latency Measurement
    latencies_ms = []
    predictions = {}
    print(f"Evaluating {len(query_subset)} queries with Top-{top_k} candidates in 1 pass...")
    start_total_time = time.perf_counter()

    pbar = tqdm(query_subset, desc=f"Evaluating {model_key} (Joint)", unit="query", dynamic_ncols=True, leave=True)
    for qid in pbar:
        query_text = queries[qid]
        candidates = candidate_pool[qid][:top_k]

        t0 = time.perf_counter()
        if adapter is not None:
            try:
                ranked = adapter.predict_joint(query_text, candidates)
                ranked_ids = [c["id"] for c in ranked]
            except Exception as e:
                print(f"\nError predicting query {qid}: {e}")
                ranked_ids = [c["id"] for c in candidates]
        else:
            # BM25 baseline (already ranked by BM25 score)
            ranked_ids = [c["id"] for c in candidates]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        predictions[qid] = ranked_ids

        pbar.set_postfix({"avg_ms": f"{np.mean(latencies_ms):.1f}"}, refresh=False)

    total_eval_time = time.perf_counter() - start_total_time
    p50_latency = float(np.percentile(latencies_ms, 50))
    p95_latency = float(np.percentile(latencies_ms, 95))
    throughput = len(query_subset) / total_eval_time if total_eval_time > 0 else 0.0

    # Quality metrics
    quality_metrics = evaluate_ranking(predictions, qrels)
    print(f"\nQuality Results for {model_key} (Joint): {quality_metrics}")

    # Resource metrics
    resource_metrics = {
        "model": model_key,
        "parameters": param_count,
        "model_size_mb": round(model_size_mb, 2),
        "ram_mb": round(ram_usage_mb, 2),
        "vram_mb": round(get_vram_mb(), 2),
        "load_time_sec": round(load_time_sec, 2),
        "latency_p50_ms": round(p50_latency, 2),
        "latency_p95_ms": round(p95_latency, 2),
        "throughput_qps": round(throughput, 2)
    }

    # Save predictions
    os.makedirs("results", exist_ok=True)
    safe_name = model_key.replace("/", "_").replace(" ", "_")
    with open(f"results/predictions_joint_{safe_name}.json", "w") as f:
        json.dump(predictions, f, indent=2)

    return {
        "resource": resource_metrics,
        "quality": {
            "model": model_key,
            "recall@5": round(quality_metrics["recall@5"], 4),
            "recall@10": round(quality_metrics["recall@10"], 4),
            "mrr@10": round(quality_metrics["mrr@10"], 4),
            "ndcg@10": round(quality_metrics["ndcg@10"], 4)
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Joint/Listwise Benchmark for Rerankers on BEIR SciFact")
    parser.add_argument("--model", type=str, default="all",
                        choices=["all", "bm25", "kev", "bge"])
    parser.add_argument("--num_queries", type=int, default=10,
                        help="Number of queries to benchmark (default: 10)")
    parser.add_argument("--top_k", type=int, default=20,
                        help="Number of candidates to evaluate in 1 pass (default: 20)")
    parser.add_argument("--threads", type=int, default=2,
                        help="Number of CPU threads for PyTorch (default: 2)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    corpus, queries, qrels = load_scifact_dataset()
    candidate_pool = generate_candidate_pool(corpus, queries, top_k=max(20, args.top_k))

    all_qids = sorted(list(queries.keys()))
    query_subset = all_qids[:args.num_queries]
    print(f"Benchmarking Joint Evaluation on {len(query_subset)} queries with Top-{args.top_k} candidates in 1 pass.")

    models_to_run = []
    if args.model in ["all", "bm25"]:
        models_to_run.append(("BM25 only", None))
    if args.model in ["all", "kev"]:
        models_to_run.append(("Kev (Joint)", KevRerankerAdapter(checkpoint="checkpoints/kev-0.8b", device="cpu")))
    if args.model in ["all", "bge"]:
        models_to_run.append(("BGE-reranker-v2-m3 (Joint)", BGERerankerAdapter(checkpoint="checkpoints/bge-reranker-v2-m3", device="cpu")))

    resource_path = "results/resource_joint.csv"
    quality_path = "results/reranking_metrics_joint.csv"

    resource_rows = []
    quality_rows = []
    if os.path.exists(resource_path):
        resource_rows = pd.read_csv(resource_path).to_dict(orient="records")
    if os.path.exists(quality_path):
        quality_rows = pd.read_csv(quality_path).to_dict(orient="records")

    for model_name, adapter in models_to_run:
        result = run_joint_benchmark_for_model(
            model_key=model_name,
            adapter=adapter,
            candidate_pool=candidate_pool,
            queries=queries,
            qrels=qrels,
            query_subset=query_subset,
            top_k=args.top_k
        )

        resource_rows = [r for r in resource_rows if r["model"] != model_name] + [result["resource"]]
        quality_rows = [q for q in quality_rows if q["model"] != model_name] + [result["quality"]]

        pd.DataFrame(resource_rows).to_csv(resource_path, index=False)
        pd.DataFrame(quality_rows).to_csv(quality_path, index=False)
        print(f"Saved updated results to {resource_path} and {quality_path}")

        del adapter
        gc.collect()
        time.sleep(2)

    print("\nJoint Benchmark completed successfully.")


if __name__ == "__main__":
    main()
