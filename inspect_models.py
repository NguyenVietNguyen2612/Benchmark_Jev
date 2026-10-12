"""
Model Inspection script for the 4 Jev-like models and 2 baselines.
Inspects:
- Checkpoint used
- Parameter count
- Model size (MB)
- License
- Local inference support
- CPU/GPU support
- Input/output format
- Context length
- Dependencies
- Official inference method
"""

import json

MODELS_INSPECTION = {
    "Laya": {
        "repo": "https://github.com/NandhaKishorM/laya",
        "checkpoint": "convaiinnovations/laya",
        "backbone": "ModernBERT-large",
        "parameters": "421M (421,293,827)",
        "model_size_mb": 846.5,
        "license": "Apache 2.0",
        "local_inference_support": True,
        "cpu_gpu_support": "CPU, CUDA, XPU (Intel), MPS",
        "input_format": "State (str/dict) + Questions dict ({qid: {'type': 'noul'|'choice'|'score', 'instructions': ...}})",
        "output_format": "JSON dict: {'answers': {qid: {'type': ..., 'noul': float, 'confidence': float}}}",
        "context_length": "512 tokens (laya base) / 1024-8192 tokens (laya-multilingual)",
        "dependency": "laya, torch, transformers, huggingface_hub",
        "official_inference_method": "laya.load(...) or laya.Router().predict(state, questions)"
    },
    "Kev": {
        "repo": "https://github.com/jaredpalmer/kev",
        "checkpoint": "jaredpalmer/kev-0.8b",
        "backbone": "Qwen/Qwen3.5-0.8B-Base + LoRA & pointer head",
        "parameters": "753M (752,917,824)",
        "model_size_mb": 1505.8,
        "license": "Apache 2.0",
        "local_inference_support": True,
        "cpu_gpu_support": "CPU, CUDA, ROCm, Apple MLX (MPS)",
        "input_format": "SystemOne request: state (str/dict) + questions dict ({qid: Noul/Choice/Score})",
        "output_format": "SystemOne response: {'answers': {qid: {'type': 'noul', 'noul': float, 'probabilities': ...}}}",
        "context_length": "8,192 tokens (validated up to 65k on MLX)",
        "dependency": "kev, torch, transformers, peft, accelerate, pydantic",
        "official_inference_method": "Checkpoint.load(...) + admit(...) + model.forward(...) or python -m kev.serve"
    },
    "NanoJev": {
        "repo": "https://github.com/TianyuCodings/NanoJev",
        "checkpoint": "C-Tianyu/NanoJev (revision: unified-games-v1)",
        "backbone": "Qwen/Qwen3-0.6B + DecisionModel (LayerNorm + Linear scalar head + MultiheadAttention)",
        "parameters": "596M (596,250,498)",
        "model_size_mb": 2385.0,
        "license": "Apache 2.0",
        "local_inference_support": True,
        "cpu_gpu_support": "CUDA (official script has CUDA assertion); PyTorch DecisionModel core runs on CPU",
        "input_format": "{'states': [{'id': ..., 'state': ..., 'questions': {qid: {'type': 'boolean', 'instructions': ...}}}]}",
        "output_format": "{'states': [{'answers': {qid: {'type': 'boolean', 'probabilities': {'true': float}, 'p_true': float}}}]}",
        "context_length": "8,192 tokens (backbone limit: 32,768)",
        "dependency": "torch, transformers, safetensors",
        "official_inference_method": "DecisionModel forward over structured candidate leaf tokens (serve_decisions.py / predict_toy_decisions.py)"
    },
    "SemIf-OpenJev": {
        "repo": "https://github.com/TheoLeeCJ/SemIf-OpenJev",
        "checkpoint": "Qwen/Qwen3-0.6B (revision: c1899de289a04d12100db370d81485cdf75e47ca)",
        "backbone": "Qwen3-0.6B CausalLM",
        "parameters": "596M (596,220,928)",
        "model_size_mb": 1192.4,
        "license": "Apache 2.0",
        "local_inference_support": True,
        "cpu_gpu_support": "CPU, CUDA, Apple Silicon (MPS/MLX), llama.cpp GGUF",
        "input_format": "{'id': ..., 'state': ..., 'question': ..., 'options': [{'id': ..., 'description': ...}]}",
        "output_format": "Direct option logits & probabilities: {'probabilities': [p1, p2], 'option_logits': [...] }",
        "context_length": "4,096 tokens (up to 32,768)",
        "dependency": "semif-phase1, torch, transformers",
        "official_inference_method": "semif_phase1.direct.score(...) or semif-score CLI"
    },
    "BGE-reranker-v2-m3": {
        "repo": "https://huggingface.co/BAAI/bge-reranker-v2-m3",
        "checkpoint": "BAAI/bge-reranker-v2-m3",
        "backbone": "XLM-RoBERTa",
        "parameters": "567M (567,422,977)",
        "model_size_mb": 1134.8,
        "license": "Apache 2.0",
        "local_inference_support": True,
        "cpu_gpu_support": "CPU, CUDA, MPS",
        "input_format": "Pair [query, document_text]",
        "output_format": "Scalar relevance logit / score",
        "context_length": "8,192 tokens",
        "dependency": "sentence-transformers, torch, transformers",
        "official_inference_method": "CrossEncoder.predict([[query, doc], ...])"
    },
    "Jina-reranker-v3": {
        "repo": "https://huggingface.co/jinaai/jina-reranker-v3",
        "checkpoint": "jinaai/jina-reranker-v3",
        "backbone": "Qwen3 base + causal self-attention ranking head",
        "parameters": "596M (596,220,928)",
        "model_size_mb": 1192.4,
        "license": "Apache 2.0",
        "local_inference_support": True,
        "cpu_gpu_support": "CPU, CUDA, MPS, vLLM",
        "input_format": "query (str), documents (List[str])",
        "output_format": "List[Dict]: [{'index': int, 'relevance_score': float, 'document': str}]",
        "context_length": "131,072 tokens",
        "dependency": "transformers (trust_remote_code=True), torch",
        "official_inference_method": "AutoModel.from_pretrained('jinaai/jina-reranker-v3', trust_remote_code=True).rerank(query, docs)"
    }
}

if __name__ == "__main__":
    print(json.dumps(MODELS_INSPECTION, indent=2, ensure_ascii=False))
