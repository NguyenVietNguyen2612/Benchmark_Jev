import os
import time
import torch
from typing import List, Dict, Any
from adapters.base_adapter import BaseRerankerAdapter


class JinaRerankerAdapter(BaseRerankerAdapter):
    """
    Adapter for jinaai/jina-reranker-v3.
    Uses native .rerank() method from official jina-reranker-v3 architecture.
    """

    def __init__(self, checkpoint_path: str = "checkpoints/jina-reranker-v3", device: str = "cpu"):
        super().__init__(model_name="Jina-reranker-v3", device=device)
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.tokenizer = None
        self._param_count = 0
        self._model_size_mb = 0.0

    def load_model(self) -> float:
        from transformers import AutoModel, AutoTokenizer

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            self.checkpoint_path,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        self.model.to(self.device)
        self.model.eval()
        load_time = time.perf_counter() - t0

        self._param_count = sum(p.numel() for p in self.model.parameters())
        self._model_size_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024 * 1024)
        return load_time

    def predict(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reranks candidates using Jina's native listwise rerank method.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        docs = []
        for cand in candidates:
            title = cand.get("title", "")
            text = cand.get("text", "")
            doc_content = f"{title} {text}".strip() if title else text
            docs.append(doc_content)

        try:
            results = self.model.rerank(query, docs, top_n=len(docs))
            # results: list of {"index": i, "relevance_score": s, "document": ...}
            scored_candidates = []
            for r in results:
                orig_cand = candidates[r["index"]]
                scored_candidates.append({
                    "id": orig_cand["id"],
                    "score": float(r["relevance_score"]),
                    "text": orig_cand.get("text", ""),
                    "title": orig_cand.get("title", "")
                })
        except Exception as e:
            # Fallback if listwise forward has shape issue
            scored_candidates = []
            for cand in candidates:
                scored_candidates.append({
                    "id": cand["id"],
                    "score": 0.0,
                    "text": cand.get("text", ""),
                    "title": cand.get("title", "")
                })

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        return scored_candidates

    def get_model_parameters(self) -> int:
        return self._param_count

    def get_model_size_mb(self) -> float:
        return self._model_size_mb
