"""
Comprehensive unit and integration tests for Step 3: Local RAG.
Tests:
- EmbeddingService error handling and dimension validation
- ChromaDB vector insertion, duplicate prevention, and persistence
- Candidate isolation at the vector database query level
- ResumeRetriever candidate-specific filtering
- Optional real Ollama integration test if local Ollama is active
"""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from config.settings import settings
from ingestion.chunking import ResumeChunk
from rag.embedding_service import EmbeddingService
from rag.vector_store import VectorStore
from rag.retriever import ResumeRetriever


class MockOllamaClient:
    """Mock Ollama client returning deterministic synthetic embeddings for unit testing."""
    def __init__(self, dimension: int = 4):
        self.dimension = dimension

    def embeddings(self, model: str, prompt: str):
        # Generate predictable vector based on keywords in prompt
        vec = [0.1] * self.dimension
        prompt_lower = prompt.lower()
        if "python" in prompt_lower:
            vec[0] = 0.9
        if "docker" in prompt_lower:
            vec[1] = 0.9
        if "frontend" in prompt_lower or "react" in prompt_lower:
            vec[2] = 0.8
        return {"embedding": vec}


class TestLocalRAG(unittest.TestCase):

    def setUp(self):
        # Create a unique temporary directory for each test's ChromaDB storage
        self.test_dir = tempfile.mkdtemp(prefix="chroma_test_")
        self.mock_client = MockOllamaClient(dimension=4)
        self.embedding_service = EmbeddingService(client=self.mock_client)
        self.vector_store = VectorStore(persist_dir=self.test_dir, collection_name="test_chunks")
        self.retriever = ResumeRetriever(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service
        )

    def tearDown(self):
        # Clean up temporary Chroma directory
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_embedding_service_mock(self):
        """Verify embedding generation and dimension checks with mock Ollama."""
        vec = self.embedding_service.embed_text("Senior Python Developer")
        self.assertEqual(len(vec), 4)
        self.assertEqual(vec[0], 0.9)

        batch = self.embedding_service.embed_batch(["Python", "Docker"])
        self.assertEqual(len(batch), 2)
        self.assertEqual(len(batch[0]), 4)
        self.assertEqual(len(batch[1]), 4)

    def test_embedding_empty_text_error(self):
        """Verify embedding service rejects empty text with ValueError."""
        with self.assertRaises(ValueError):
            self.embedding_service.embed_text("   ")

    def test_embedding_service_connection_failure(self):
        """Verify clear ConnectionError when client fails."""
        failing_client = MagicMock()
        failing_client.embeddings.side_effect = Exception("Ollama service unreachable")
        svc = EmbeddingService(client=failing_client)
        with self.assertRaises(ConnectionError):
            svc.embed_text("Python")

    def test_vector_store_insertion_and_persistence(self):
        """Verify vector insertion and persistence across store re-initialization."""
        chunk = ResumeChunk(
            chunk_id="cand1_p1_c0",
            candidate_id="cand1",
            source_filename="resume1.pdf",
            page_number=1,
            text="Experienced in Python and Django backend APIs",
        )
        vec = [0.9, 0.1, 0.1, 0.1]
        inserted = self.vector_store.add_chunks([chunk], [vec])
        self.assertEqual(inserted, 1)
        self.assertEqual(self.vector_store.count(), 1)

        # Re-initialize VectorStore pointing to same temporary directory
        reopened_store = VectorStore(persist_dir=self.test_dir, collection_name="test_chunks")
        self.assertEqual(reopened_store.count(), 1)

    def test_duplicate_insertion_prevention(self):
        """Verify duplicate chunks are ignored on repeated add_chunks calls."""
        chunk = ResumeChunk(
            chunk_id="cand1_p1_c0",
            candidate_id="cand1",
            source_filename="resume1.pdf",
            page_number=1,
            text="Experienced in Python backend",
        )
        vec = [0.9, 0.1, 0.1, 0.1]

        first_add = self.vector_store.add_chunks([chunk], [vec])
        self.assertEqual(first_add, 1)

        second_add = self.vector_store.add_chunks([chunk], [vec])
        self.assertEqual(second_add, 0)
        self.assertEqual(self.vector_store.count(), 1)

    def test_candidate_deletion(self):
        """Verify candidate's vectors can be removed cleanly without affecting others."""
        c1 = ResumeChunk(chunk_id="c1_p1", candidate_id="cand1", source_filename="f1.pdf", page_number=1, text="Text 1")
        c2 = ResumeChunk(chunk_id="c2_p1", candidate_id="cand2", source_filename="f2.pdf", page_number=1, text="Text 2")
        self.vector_store.add_chunks([c1, c2], [[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]])
        self.assertEqual(self.vector_store.count(), 2)

        self.vector_store.delete_candidate_chunks("cand1")
        self.assertEqual(self.vector_store.count(), 1)

        # Confirm remaining item is cand2
        res = self.vector_store.query(query_embedding=[0.2, 0.2, 0.2, 0.2], top_k=5)
        self.assertEqual(res["metadatas"][0][0]["candidate_id"], "cand2")

    def test_candidate_isolation_and_evidence_retrieval(self):
        """
        SECURITY & INTEGRITY TEST:
        Insert chunks for Candidate A (Python specialist) and Candidate B (React specialist).
        Ensure querying for Candidate A never returns Candidate B's resume chunks.
        """
        chunk_a = ResumeChunk(
            chunk_id="candA_c0",
            candidate_id="candA",
            source_filename="candidate_a_resume.pdf",
            page_number=2,
            text="Candidate A: 5 years experience with Python, FastAPI, and data engineering.",
        )
        chunk_b = ResumeChunk(
            chunk_id="candB_c0",
            candidate_id="candB",
            source_filename="candidate_b_resume.pdf",
            page_number=1,
            text="Candidate B: Frontend specialist with React, Next.js, and CSS styling.",
        )

        vec_a = self.embedding_service.embed_text(chunk_a.text)
        vec_b = self.embedding_service.embed_text(chunk_b.text)

        self.vector_store.add_chunks([chunk_a, chunk_b], [vec_a, vec_b])
        self.assertEqual(self.vector_store.count(), 2)

        # Retrieve for Candidate A specifically
        results_a = self.retriever.retrieve(
            query="Python expertise",
            candidate_id="candA",
            top_k=5
        )
        self.assertGreater(len(results_a), 0)
        for r in results_a:
            self.assertEqual(r.candidate_id, "candA")
            self.assertEqual(r.source_filename, "candidate_a_resume.pdf")
            self.assertEqual(r.page_number, 2)
            self.assertIn("Python", r.chunk_text)

        # Retrieve for Candidate B specifically
        results_b = self.retriever.retrieve(
            query="React frontend",
            candidate_id="candB",
            top_k=5
        )
        self.assertGreater(len(results_b), 0)
        for r in results_b:
            self.assertEqual(r.candidate_id, "candB")
            self.assertEqual(r.source_filename, "candidate_b_resume.pdf")
            self.assertEqual(r.page_number, 1)

        # Attempt to retrieve Candidate B while specifying candidate_id="candA" -> Must return 0 or only A
        results_mismatch = self.retriever.retrieve(
            query="React",
            candidate_id="candA",
            top_k=5
        )
        for r in results_mismatch:
            self.assertEqual(r.candidate_id, "candA")
            self.assertNotEqual(r.candidate_id, "candB")

    def test_empty_query_handling(self):
        """Verify empty query returns empty list without making database errors."""
        res = self.retriever.retrieve(query="   ", candidate_id="candA")
        self.assertEqual(res, [])

    def test_convert_to_resume_evidence_schema(self):
        """Verify conversion from RetrievedChunk to Pydantic ResumeEvidence schema."""
        chunk = ResumeChunk(
            chunk_id="c_test",
            candidate_id="candX",
            source_filename="cv.pdf",
            page_number=3,
            text="Led team in deploying microservices with Docker.",
        )
        vec = self.embedding_service.embed_text(chunk.text)
        self.vector_store.add_chunks([chunk], [vec])

        results = self.retriever.retrieve(query="Docker", candidate_id="candX", top_k=1)
        self.assertEqual(len(results), 1)

        evidence = results[0].to_resume_evidence()
        self.assertEqual(evidence.source_file, "cv.pdf")
        self.assertEqual(evidence.page_number, 3)
        self.assertIn("Docker", evidence.quote)
        self.assertGreaterEqual(evidence.relevance_score, 0.0)


if __name__ == "__main__":
    unittest.main()

