#!/usr/bin/env bash
# run_manual.sh - Run RAG Reranker Benchmark safely on CPU without crashing VSCode

set -e

# Default arguments
MODEL="${1:-bm25}"
NUM_QUERIES="${2:-50}"
THREADS="${3:-2}"

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKSPACE_DIR"

mkdir -p logs results

echo "=========================================================="
echo " Starting Safe Benchmark Run"
echo " Model:       $MODEL"
echo " Num Queries: $NUM_QUERIES"
echo " CPU Threads: $THREADS (Nice level: 19)"
echo " Timestamp:   $(date)"
echo "=========================================================="

# Activate virtualenv
source "$WORKSPACE_DIR/.venv/bin/activate"

# Enforce strict thread limits to prevent CPU starvation and VSCode disconnects
export OMP_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export VECLIB_MAXIMUM_THREADS=$THREADS
export NUMEXPR_NUM_THREADS=$THREADS

# Disable extraneous HuggingFace / Transformers progress bars
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# Run with nice -n 19 directly in terminal so tqdm updates in-place on 1 single line
nice -n 19 python3 benchmark.py --model "$MODEL" --num_queries "$NUM_QUERIES" --threads "$THREADS"

echo "=========================================================="
echo " Finished Benchmark Run for $MODEL"
echo " Results updated in:"
echo "   - results/resource.csv"
echo "   - results/reranking_metrics.csv"
echo "=========================================================="
