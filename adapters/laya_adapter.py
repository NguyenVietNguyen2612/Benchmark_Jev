
import os
import time
from typing import List, Dict, Any
from adapters.base_adapter import BaseRerankerAdapter


class LayaRerankerAdapter(BaseRerankerAdapter):
    """
    Adapter for Laya System 1 Decision Model (convaiinnovations/laya).
    Uses 'noul' (binary judgment) to predict relevance probability.
    """

    def __init__(self, checkpoint: str = "convaiinnovations/laya", device: str = "cpu"):
        super().__init__(model_name="Laya", device=device)
        self.checkpoint = checkpoint
        self.agent = None
        self._param_count = 0
        self._model_size_mb = 0.0

    def load_model(self) -> float:
        import laya
        t0 = time.perf_counter()
        self.agent = laya.load(self.checkpoint, device=self.device)
        load_time = time.perf_counter() - t0
        self._param_count = sum(p.numel() for p in self.agent.model.parameters())
        self._model_size_mb = sum(p.numel() * p.element_size() for p in self.agent.model.parameters()) / (1024 * 1024)
        return load_time

    def predict(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reranks candidates by asking Laya a 'noul' relevance question for each candidate document.
        """
        if self.agent is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        scored_candidates = []
        for cand in candidates:
            doc_text = cand.get("text", "")
            title = cand.get("title", "")
            state = f"{title}\n\n{doc_text}".strip() if title else doc_text
            
            questions = {
                "relevant": {
                    "type": "noul",
                    "instructions": f"Does this document provide relevant evidence for the query: {query}?"
                }
            }
            try:
                res = self.agent.predict(state, questions)
                score = float(res.get("answers", {}).get("relevant", {}).get("noul", 0.0))
            except Exception as e:
                score = 0.0

            scored_candidates.append({
                "id": cand["id"],
                "score": score,
                "text": doc_text,
                "title": title
            })

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        return scored_candidates

    def get_model_parameters(self) -> int:
        return self._param_count

    def get_model_size_mb(self) -> float:
        return self._model_size_mb
