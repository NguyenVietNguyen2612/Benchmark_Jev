#!/usr/bin/env bash
# run_joint.sh - Run Joint/Listwise Reranker Benchmark (Top-K candidates in 1 pass)

set -e

# Arguments
MODEL="${1:-kev}"          # Choices: kev, bge, bm25, all
NUM_QUERIES="${2:-10}"     # Number of queries (default: 10)
TOP_K="${3:-20}"           # Candidates per query (default: 20)
THREADS="${4:-2}"          # CPU threads (default: 2)

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKSPACE_DIR"

mkdir -p results

echo "=========================================================="
echo " Starting Safe Joint Benchmark Run (All-in-One Pass)"
echo " Model:       $MODEL"
echo " Num Queries: $NUM_QUERIES"
echo " Top-K Cands: $TOP_K in 1 pass"
echo " CPU Threads: $THREADS (Nice level: 19)"
echo " Timestamp:   $(date)"
echo "=========================================================="

# Activate virtualenv
source "$WORKSPACE_DIR/.venv/bin/activate"

# Strict CPU limits to keep system smooth
export OMP_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export VECLIB_MAXIMUM_THREADS=$THREADS
export NUMEXPR_NUM_THREADS=$THREADS

# Silence secondary progress bars
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# Run with nice -n 19 directly in terminal
nice -n 19 python3 benchmark_joint.py --model "$MODEL" --num_queries "$NUM_QUERIES" --top_k "$TOP_K" --threads "$THREADS"

echo "=========================================================="
echo " Finished Joint Benchmark Run for $MODEL"
echo " Results saved to:"
echo "   - results/resource_joint.csv"
echo "   - results/reranking_metrics_joint.csv"
echo "=========================================================="
