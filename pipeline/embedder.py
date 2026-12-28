import numpy as np
from fastembed import TextEmbedding


class FinPulseEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.dim = 384
        self._model = TextEmbedding(model_name=model_name)

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        return [np.asarray(v, dtype=np.float32) for v in self._model.embed(texts)]

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]
