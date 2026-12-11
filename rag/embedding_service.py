from typing import List, Optional
import ollama
from config.settings import settings

class EmbeddingService:
    """
    Local embedding service connecting to Ollama's nomic-embed-text model.
    Runs entirely on the local machine with no external network calls or paid APIs.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Optional[ollama.Client] = None
    ):
        self.base_url = base_url or settings.ollama_base_url
        self.model_name = model_name or settings.embedding_model
        # Allow passing mock client for unit testing
        self.client = client or ollama.Client(host=self.base_url)

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding vector for a single piece of text.
        Handles empty text gracefully by returning an empty vector or raising a clear error.
        """
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Cannot generate embedding for empty or whitespace-only text.")

        try:
            response = self.client.embeddings(
                model=self.model_name,
                prompt=clean_text
            )
            embedding = response.get("embedding")
            if not embedding or not isinstance(embedding, list):
                raise ValueError(f"Invalid embedding returned by Ollama model '{self.model_name}'")
            return embedding
        except Exception as e:
            raise ConnectionError(
                f"Failed to generate embedding with Ollama model '{self.model_name}' at {self.base_url}: {str(e)}"
            )

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts sequentially.
        Ensures consistent dimensions and fails cleanly if any input is invalid.
        """
        if not texts:
            return []

        embeddings: List[List[float]] = []
        expected_dim: Optional[int] = None

        for idx, text in enumerate(texts):
            vec = self.embed_text(text)
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                raise ValueError(
                    f"Dimension mismatch at index {idx}: expected {expected_dim}, got {len(vec)}"
                )
            embeddings.append(vec)

        return embeddings

