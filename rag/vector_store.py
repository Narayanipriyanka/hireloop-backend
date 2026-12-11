import sys
import types
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

# Workaround: Windows Application Control may block grpc._cython.cygrpc.pyd,
# which chromadb's telemetry module imports at load time via opentelemetry-exporter-otlp-proto-grpc.
# Stubbing OTLPSpanExporter when not already loaded avoids loading cygrpc for local PersistentClient usage.
_OTLP_GRPC_MOD = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
if _OTLP_GRPC_MOD not in sys.modules:
    _stub = types.ModuleType(_OTLP_GRPC_MOD)
    _stub.OTLPSpanExporter = object  # type: ignore[attr-defined]
    sys.modules[_OTLP_GRPC_MOD] = _stub

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from ingestion.chunking import ResumeChunk

class VectorStore:
    """
    Local vector database wrapper using ChromaDB PersistentClient.
    Stores and indexes resume text chunks, embeddings, and candidate metadata.
    Enforces candidate-level data isolation and prevents duplicate insertions.
    """

    DEFAULT_COLLECTION_NAME = "resume_chunks"

    def __init__(
        self,
        persist_dir: Optional[Union[str, Path]] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME
    ):
        self.persist_dir = Path(persist_dir or settings.chroma_db_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # Direct in-process persistent client
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Local resume chunks storage for AI screening"}
        )

    def add_chunks(
        self,
        chunks: List[ResumeChunk],
        embeddings: List[List[float]],
        content_hash: Optional[str] = None
    ) -> int:
        """
        Inserts resume chunks and their embeddings into ChromaDB.
        Idempotent: skips chunks that already exist to prevent duplicate vector entries.
        Returns the count of newly inserted chunks.
        """
        if not chunks:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: received {len(chunks)} chunks and {len(embeddings)} embeddings."
            )

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        vectors: List[List[float]] = []

        # Check existing IDs to prevent duplicates
        chunk_ids = [c.chunk_id for c in chunks]
        existing_records = self.collection.get(ids=chunk_ids)
        existing_ids = set(existing_records["ids"]) if existing_records and "ids" in existing_records else set()

        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            if chunk.chunk_id in existing_ids:
                continue

            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            vectors.append(emb)
            metadatas.append({
                "candidate_id": chunk.candidate_id,
                "source_filename": chunk.source_filename,
                "page_number": int(chunk.page_number),
                "chunk_index": idx,
                "content_hash": content_hash or ""
            })

        if ids:
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=vectors,
                metadatas=metadatas
            )

        return len(ids)

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 3,
        candidate_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Performs vector similarity search.
        CRITICAL SECURITY REQUIREMENT:
        When candidate_id is specified, the filter is applied directly at the vector database query level (`where={"candidate_id": candidate_id}`).
        """
        where_filter: Optional[Dict[str, Any]] = None
        if candidate_id:
            where_filter = {"candidate_id": candidate_id}

        # Guard against requesting more results than total documents
        count = self.collection.count()
        actual_k = min(top_k, count) if count > 0 else 1

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=actual_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        return results

    def delete_candidate_chunks(self, candidate_id: str) -> None:
        """Deletes all chunks belonging to a specific candidate."""
        if not candidate_id:
            return
        self.collection.delete(where={"candidate_id": candidate_id})

    def count(self) -> int:
        """Returns total number of chunks stored in the collection."""
        return self.collection.count()

    def clear(self) -> None:
        """Clears the collection completely (useful for tests and resets)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Local resume chunks storage for AI screening"}
        )

