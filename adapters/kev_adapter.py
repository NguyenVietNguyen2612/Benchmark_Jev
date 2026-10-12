import time
import torch
from typing import List, Dict, Any
from adapters.base_adapter import BaseRerankerAdapter


class KevRerankerAdapter(BaseRerankerAdapter):
    """
    Adapter for Kev decision model (jaredpalmer/kev-0.8b).
    Uses 'noul' (binary judgment) to predict relevance probability.
    """

    def __init__(self, checkpoint: str = "jaredpalmer/kev-0.8b", device: str = "cpu"):
        super().__init__(model_name="Kev", device=device)
        self.checkpoint = checkpoint
        self.tok = None
        self.model = None
        self._param_count = 0
        self._model_size_mb = 0.0

    def load_model(self) -> float:
        from kev.checkpoint import Checkpoint, LoadOptions

        t0 = time.perf_counter()
        ck = Checkpoint(self.checkpoint)
        self.tok, self.model = ck.load(self.device, LoadOptions.from_env())
        load_time = time.perf_counter() - t0

        self._param_count = sum(p.numel() for p in self.model.parameters())
        self._model_size_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024 * 1024)
        return load_time

    def predict(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reranks candidates by asking Kev a 'noul' relevance question for each candidate document.
        """
        if self.model is None or self.tok is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        from kev.model import admit
        from kev.api import SystemOneRequest, to_record, to_answers

        scored_candidates = []
        for cand in candidates:
            doc_text = cand.get("text", "")
            title = cand.get("title", "")
            state = f"{title}\n\n{doc_text}".strip() if title else doc_text

            req_payload = {
                "state": state,
                "questions": {
                    "relevant": {
                        "type": "noul",
                        "instructions": f"Does this document provide relevant evidence for the query: {query}?"
                    }
                }
            }
            try:
                s1_req = SystemOneRequest.model_validate(req_payload)
                rec, meta = to_record(s1_req)
                enc = admit(self.model, self.tok, rec)
                with torch.no_grad():
                    logits = self.model.forward(enc)
                probs = [torch.softmax(z, -1).tolist() for z in logits]
                answers = to_answers(probs, meta)
                score = float(answers.get("relevant", {}).get("noul", 0.0))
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

    def predict_joint(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reranks ALL Top-K candidates together in a single prompt and single forward pass.
        Combines candidates into one shared state and asks Kev to evaluate all candidates simultaneously.
        """
        if self.model is None or self.tok is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        if not candidates:
            return []

        from kev.model import admit
        from kev.api import SystemOneRequest, to_record, to_answers

        # Build unified state with all candidate documents and titles
        state_parts = [f"Query: {query}\n\nCandidate Documents:"]
        questions = {}
        for idx, cand in enumerate(candidates, start=1):
            title = cand.get("title", "")
            doc_text = cand.get("text", "")
            doc_content = f"{title}\n{doc_text}".strip() if title else doc_text
            state_parts.append(f"[Candidate {idx}]\n{doc_content}")
            questions[f"cand_{idx}"] = {
                "type": "noul",
                "instructions": f"Does Candidate [{idx}] provide relevant evidence for the query: {query}?"
            }

        unified_state = "\n\n".join(state_parts)

        req_payload = {
            "state": unified_state,
            "questions": questions
        }

        try:
            s1_req = SystemOneRequest.model_validate(req_payload)
            rec, meta = to_record(s1_req)
            enc = admit(self.model, self.tok, rec)
            with torch.no_grad():
                logits = self.model.forward(enc)
            probs = [torch.softmax(z, -1).tolist() for z in logits]
            answers = to_answers(probs, meta)

            scored_candidates = []
            for idx, cand in enumerate(candidates, start=1):
                score = float(answers.get(f"cand_{idx}", {}).get("noul", 0.0))
                scored_candidates.append({
                    "id": cand["id"],
                    "score": score,
                    "text": cand.get("text", ""),
                    "title": cand.get("title", "")
                })
        except Exception as e:
            print(f"Error in Kev predict_joint: {e}")
            scored_candidates = [
                {"id": cand["id"], "score": 0.0, "text": cand.get("text", ""), "title": cand.get("title", "")}
                for cand in candidates
            ]

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        return scored_candidates

    def get_model_parameters(self) -> int:
        return self._param_count

    def get_model_size_mb(self) -> float:
        return self._model_size_mb
