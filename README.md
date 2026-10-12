# Benchmark 4 Jev-like Decision Models as RAG Rerankers

Benchmarking 4 Jev-like decision models (`Laya`, `Kev`, `NanoJev`, `SemIf-OpenJev`) strictly as **RAG Rerankers** on the **BEIR SciFact** dataset, compared against standard reranker baselines (`BAAI/bge-reranker-v2-m3`, `jinaai/jina-reranker-v3`) and a pure BM25 baseline.

---

## 1. Overview & Fairness Pipeline

All models receive the **exact same candidate pool** retrieved by BM25 (Top-20 candidates per query) to ensure a strictly fair reranking evaluation:

$$\text{Query} \longrightarrow \text{BM25 Retrieval} \longrightarrow \text{Top-20 Candidates} \longrightarrow \text{Reranker} \longrightarrow \text{Evaluation}$$

### Models Evaluated:
1. **Laya** (`convaiinnovations/laya` - ModernBERT-large, 421M params)
2. **Kev** (`jaredpalmer/kev-0.8b` - Qwen3.5-0.8B + LoRA & Pointer Head, 753M params)
3. **NanoJev** (`C-Tianyu/NanoJev` - Qwen3-0.6B + DecisionModel, 596M params)
4. **SemIf-OpenJev** (`Qwen/Qwen3-0.6B` - Qwen3-0.6B CausalLM, 596M params)
5. **BGE-reranker-v2-m3** (`BAAI/bge-reranker-v2-m3` - XLM-RoBERTa Cross-Encoder, 567M params)
6. **Jina-reranker-v3** (`jinaai/jina-reranker-v3` - Qwen3 base + Causal Ranking Head, 596M params)
7. **BM25 only** (Pure keyword baseline without neural reranking)

---

## 2. Benchmark Results

Measured under identical CPU environment (Intel Core i5-6500, 2 threads, 16GB RAM) on BEIR SciFact (Top-20 candidates per query, 10 test queries):

| Model | Params | RAM (MB) | P50 (ms) | P95 (ms) | Recall@10 | MRR@10 | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Jina-reranker-v3** | 596M | 2,654.8 | 84,714.3 | 107,686.1 | 0.8167 | **0.7625** | **0.7590** |
| **Kev** *(Jev Model)* | 753M | 4,815.9 | 64,539.4 | 76,202.7 | 0.8167 | **0.7083** | **0.7160** |
| **BGE-reranker-v2-m3** | 567M | **679.0** | 44,272.2 | 44,477.6 | **0.8667** | 0.6750 | 0.7107 |
| **BM25 only** *(Baseline)* | 0 | **0.0** | **0.0** | **0.0** | **0.8667** | 0.6417 | 0.6838 |
| **Laya** *(Jev Model)* | **421M** | 1,915.4 | 61,344.6 | 63,288.9 | 0.6667 | 0.2567 | 0.3487 |
| **SemIf-OpenJev** *(Jev Model)* | 596M | 2,640.2 | 58,356.8 | 67,573.1 | 0.5167 | 0.2525 | 0.3096 |
| **NanoJev** *(Jev Model)* | 596M | 2,646.5 | 37,593.3 | 40,718.2 | 0.3333 | 0.0978 | 0.1423 |

### Key Findings:
- **Kev is the only Jev-like model that outperforms BM25 and beats BGE-reranker-v2-m3**, achieving **0.7160 nDCG@10** and **0.7083 MRR@10**.
- **Laya, SemIf, and NanoJev degrade ranking performance** zero-shot compared to raw BM25.
- **BGE-reranker-v2-m3 offers the best balance for production**: low RAM (679 MB), fast inference, and solid ranking boost.

---

## 3. Project Structure

```
├── adapters/                  # Unified predict() adapters for all 6 models
│   ├── base_adapter.py
│   ├── bge_adapter.py
│   ├── jina_adapter.py
│   ├── kev_adapter.py
│   ├── laya_adapter.py
│   ├── nanojev_adapter.py
│   └── semif_adapter.py
├── datasets/                  # BEIR SciFact dataset (corpus, queries, qrels)
├── results/                   # Evaluation results (CSVs, REPORT.md, predictions)
│   ├── reranking_metrics.csv
│   ├── resource.csv
│   └── REPORT.md
├── src/                       # Dataset loaders, BM25 indexing, metric calculation
├── benchmark.py               # Pointwise benchmark execution
├── benchmark_joint.py         # Joint / Listwise evaluation module
├── inspect_models.py          # Technical inspection script
├── run_manual.sh              # Throttled safe runner script
├── run_joint.sh               # Safe joint runner script
└── setup_repos.sh             # Helper to clone subrepositories
```

---

## 4. Setup & Usage

### Step 1: Clone subrepositories & install dependencies
```bash
./setup_repos.sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e repos/laya
pip install -e repos/kev
```

### Step 2: Run Benchmark
To evaluate models pointwise:
```bash
# Evaluate Kev on 10 queries
./run_manual.sh kev 10

# Evaluate BGE on 10 queries
./run_manual.sh bge 10
```

To evaluate joint / all-in-one candidate mode:
```bash
./run_joint.sh kev 10 20
```

### Step 3: Generate Report
```bash
python3 generate_report.py
```
Outputs comprehensive comparison report to `results/REPORT.md`.
