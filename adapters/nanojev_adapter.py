import sys
import os
import time
import torch
from typing import List, Dict, Any
from adapters.base_adapter import BaseRerankerAdapter

# Ensure NanoJev scripts are importable
sys.path.append(os.path.abspath("repos/NanoJev/scripts"))


class NanoJevRerankerAdapter(BaseRerankerAdapter):
    """
    Adapter for NanoJev decision model (checkpoints/NanoJev-unified).
    Uses boolean decision head to compute relevance probability p(true).
    """

    def __init__(self, checkpoint_dir: str = "checkpoints/NanoJev-unified", device: str = "cpu"):
        super().__init__(model_name="NanoJev", device=device)
        self.checkpoint_dir = checkpoint_dir
        self.tokenizer = None
        self.model = None
        self._param_count = 0
        self._model_size_mb = 0.0

    def load_model(self) -> float:
        from train_toy_decisions import DecisionModel
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from safetensors.torch import load_file

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(self.checkpoint_dir, "tokenizer"))
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        body_config = AutoConfig.from_pretrained(os.path.join(self.checkpoint_dir, "backbone_config"))
        body_config.use_cache = False
        body = AutoModel.from_config(body_config, attn_implementation="sdpa")
        self.model = DecisionModel(body, "attention")

        weights = load_file(os.path.join(self.checkpoint_dir, "best.safetensors"), device=self.device)
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device)
        self.model.eval()
        load_time = time.perf_counter() - t0

        self._param_count = sum(p.numel() for p in self.model.parameters())
        self._model_size_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024 * 1024)
        return load_time

    def predict(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reranks candidates by scoring boolean relevance:
        p(true) for candidate document given query.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        from predict_toy_decisions import prepare_examples

        scored_candidates = []
        for cand in candidates:
            title = cand.get("title", "")
            doc_text = cand.get("text", "")
            state = f"{title}\n\n{doc_text}".strip() if title else doc_text

            payload = {
                "states": [
                    {
                        "id": str(cand["id"]),
                        "state": state,
                        "questions": {
                            "relevant": {
                                "type": "boolean",
                                "instructions": f"Does this document provide relevant evidence for the query: {query}"
                            }
                        }
                    }
                ]
            }

            try:
                examples = prepare_examples(payload, self.tokenizer, max_length=512)
                with torch.inference_mode():
                    logits, _ = self.model(examples, self.tokenizer.pad_token_id)
                scores = logits[0][:2].float()
                probs = scores.softmax(-1).tolist()
                score = float(probs[1])  # p_true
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
