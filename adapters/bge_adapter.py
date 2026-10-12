import time
import torch
from typing import List, Dict, Any
from adapters.base_adapter import BaseRerankerAdapter


class BGERerankerAdapter(BaseRerankerAdapter):
    """
    Adapter for BAAI/bge-reranker-v2-m3.
    Standard cross-encoder reranker baseline.
    """

    def __init__(self, checkpoint: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu"):
        super().__init__(model_name="BGE-reranker-v2-m3", device=device)
        self.checkpoint = checkpoint
        self.model = None
        self._param_count = 0
        self._model_size_mb = 0.0

    def load_model(self) -> float:
        from sentence_transformers import CrossEncoder

        t0 = time.perf_counter()
        self.model = CrossEncoder(self.checkpoint, max_length=512, device=self.device)
        load_time = time.perf_counter() - t0

        self._param_count = sum(p.numel() for p in self.model.model.parameters())
        self._model_size_mb = sum(p.numel() * p.element_size() for p in self.model.model.parameters()) / (1024 * 1024)
        return load_time

    def predict(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Scores [query, doc] pairs using CrossEncoder.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        pairs = []
        for cand in candidates:
            title = cand.get("title", "")
            text = cand.get("text", "")
            doc_content = f"{title} {text}".strip() if title else text
            pairs.append([query, doc_content])

        scores = self.model.predict(pairs, batch_size=len(pairs), show_progress_bar=False)

        scored_candidates = []
        for cand, score in zip(candidates, scores):
            scored_candidates.append({
                "id": cand["id"],
                "score": float(score),
                "text": cand.get("text", ""),
                "title": cand.get("title", "")
            })

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        return scored_candidates

    def predict_joint(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Evaluates all candidates in 1 single forward pass using CrossEncoder batching.
        In Cross-Encoder architecture, batching pairs evaluates all candidates simultaneously.
        """
        return self.predict(query, candidates)

    def get_model_parameters(self) -> int:
        return self._param_count

    def get_model_size_mb(self) -> float:
        return self._model_size_mb
