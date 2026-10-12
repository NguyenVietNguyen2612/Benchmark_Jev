import time
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple


class BaseRerankerAdapter(ABC):
    """
    Base class for all reranker adapters in the benchmark.
    Standard interface: predict(query, candidates) -> List[Dict[str, Any]]
    where each candidate is a dict with at least 'id' and 'text'.
    Returned list is sorted by score descending.
    """

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None

    @abstractmethod
    def load_model(self) -> float:
        """Loads the model and returns the loading time in seconds."""
        pass

    @abstractmethod
    def predict(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank a list of candidates given a query.
        candidates: List of dicts, each with keys: 'id', 'text', 'title' (optional), 'bm25_score' (optional)
        Returns: List of dicts with 'id', 'score', sorted by score descending.
        """
        pass

    @abstractmethod
    def get_model_parameters(self) -> int:
        """Returns the total number of parameters."""
        pass

    @abstractmethod
    def get_model_size_mb(self) -> float:
        """Returns model size in MB (on disk or parameter memory)."""
        pass
