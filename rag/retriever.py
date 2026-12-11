from typing import List, Optional
from pydantic import BaseModel, Field

from config.settings import settings
from rag.embedding_service import EmbeddingService
from rag.vector_store import VectorStore
from schemas.evaluation_schema import ResumeEvidence

class RetrievedChunk(BaseModel):
    """Container for retrieved candidate resume evidence."""
    chunk_text: str = Field(description="Content of the retrieved text chunk")
    candidate_id: str = Field(description="ID of the candidate this chunk belongs to")
    source_filename: str = Field(description="Original resume filename")
    page_number: int = Field(description="Page number from the original resume")
    distance: float = Field(description="ChromaDB vector distance (lower means higher similarity)")
    relevance_score: float = Field(description="Normalized similarity score between 0.0 and 1.0")

    def to_resume_evidence(self) -> ResumeEvidence:
        """Converts retrieved chunk directly into the Pydantic ResumeEvidence schema."""
        return ResumeEvidence(
            quote=self.chunk_text,
            source_file=self.source_filename,
            page_number=self.page_number,
            relevance_score=round(self.relevance_score, 4)
        )


class ResumeRetriever:
    """
    RAG Retriever for querying candidate resume chunks.
    Coordinates local embedding generation and database queries.
    Strictly enforces candidate-level vector database isolation.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        default_top_k: Optional[int] = None
    ):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.default_top_k = default_top_k or settings.retrieval_top_k

    def retrieve(
        self,
        query: str,
        candidate_id: Optional[str] = None,
        top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieves top_k semantically relevant chunks for a given requirement query.
        If candidate_id is passed, retrieval is strictly scoped to that candidate at the DB level.
        Handles empty queries and no-result scenarios gracefully.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        if self.vector_store.count() == 0:
            return []

        k = top_k or self.default_top_k
        query_vec = self.embedding_service.embed_text(clean_query)

        results = self.vector_store.query(
            query_embedding=query_vec,
            top_k=k,
            candidate_id=candidate_id
        )

        retrieved: List[RetrievedChunk] = []

        if not results or not results.get("documents") or not results["documents"][0]:
            return []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results.get("distances", [[]])[0]

        for idx, text in enumerate(documents):
            meta = metadatas[idx] if idx < len(metadatas) else {}
            dist = distances[idx] if idx < len(distances) else 1.0

            # Convert distance (L2 or cosine) into an intuitive similarity score in [0.0, 1.0]
            # Chroma default L2 squared: rel = 1 / (1 + dist)
            rel_score = 1.0 / (1.0 + max(0.0, dist))

            retrieved.append(RetrievedChunk(
                chunk_text=text,
                candidate_id=meta.get("candidate_id", ""),
                source_filename=meta.get("source_filename", ""),
                page_number=int(meta.get("page_number", 1)),
                distance=dist,
                relevance_score=rel_score
            ))

        return retrieved

