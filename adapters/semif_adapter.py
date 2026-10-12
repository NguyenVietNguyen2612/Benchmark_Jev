import os
import sys
import time
import torch
from typing import List, Dict, Any
from adapters.base_adapter import BaseRerankerAdapter

sys.path.append(os.path.abspath("repos/SemIf-OpenJev/src"))


class SemIfRerankerAdapter(BaseRerankerAdapter):
    """
    Adapter for SemIf-OpenJev (Qwen/Qwen3-0.6B).
    Uses SemIf's direct option logit readout to compute relevance probabilities.
    """

    def __init__(self, checkpoint_path: str = "checkpoints/semif-qwen3-0.6b", device: str = "cpu"):
        super().__init__(model_name="SemIf-OpenJev", device=device)
        self.checkpoint_path = checkpoint_path
        self.tokenizer = None
        self.model = None
        self._param_count = 0
        self._model_size_mb = 0.0

    def load_model(self) -> float:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.checkpoint_path,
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
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        from semif_phase1.direct import score

        scored_candidates = []
        for cand in candidates:
            title = cand.get("title", "")
            doc_text = cand.get("text", "")
            state = f"{title}\n\n{doc_text}".strip() if title else doc_text

            row = {
                "id": str(cand["id"]),
                "state": state,
                "question": f"Does this document provide relevant evidence for the query: {query}?",
                "options": [
                    {"id": "relevant", "description": "The document is relevant and answers the query."},
                    {"id": "irrelevant", "description": "The document is not relevant."}
                ]
            }

            try:
                res = score(self.model, self.tokenizer, row, {"source": "Qwen3-0.6B"})
                rel_score = float(res["probabilities"][0])
            except Exception as e:
                rel_score = 0.0

            scored_candidates.append({
                "id": cand["id"],
                "score": rel_score,
                "text": doc_text,
                "title": title
            })

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        return scored_candidates

    def get_model_parameters(self) -> int:
        return self._param_count

    def get_model_size_mb(self) -> float:
        return self._model_size_mb
