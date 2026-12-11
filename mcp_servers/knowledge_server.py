"""
Phase 4.5: Knowledge MCP Server using the official Python MCP SDK (mcp 2.3.0).
Reuses existing ResumeRetriever (ChromaDB), DatabaseService (SQLite),
and HR authorization, plus documented adapters for Mem0 and Knowledge Graph.
"""
import logging
import re
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer

from api.dependencies import ServiceContainer, get_auth_context, get_services, require_hr_auth
from rag.embedding_service import EmbeddingService
from rag.retriever import ResumeRetriever
from rag.vector_store import VectorStore
from schemas.candidate_schema import CandidateProfile

logger = logging.getLogger("mcp_servers.knowledge")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

knowledge_mcp = MCPServer("knowledge-mcp")

_PII_PATTERN = re.compile(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|\+?\d[\d\-\s]{7,}\d)")


class Mem0MemoryAdapter:
    """
    Documented local adapter for Mem0 conversational memory.
    Isolated by (user_id, session_id) and strips PII before storing.
    """

    def __init__(self):
        self._store: Dict[str, List[str]] = {}

    @staticmethod
    def _key(user_id: str, session_id: str) -> str:
        return f"{user_id}::{session_id}"

    def add(self, user_id: str, session_id: str, note: str) -> None:
        if not user_id or not session_id or not note:
            return
        sanitized = _PII_PATTERN.sub("[REDACTED_PII]", note)
        self._store.setdefault(self._key(user_id, session_id), []).append(sanitized)

    def get(self, user_id: str, session_id: str) -> List[str]:
        if not user_id or not session_id:
            return []
        return list(self._store.get(self._key(user_id, session_id), []))

    def delete(self, user_id: str, session_id: str) -> None:
        self._store.pop(self._key(user_id, session_id), None)


class KnowledgeGraphAdapter:
    """
    Lightweight graph adapter synchronized from SQLite (operational source of truth).
    Uses stable candidate_id and job_id; excludes protected characteristics.
    """

    def __init__(self, container: ServiceContainer):
        self.container = container

    def query_relationships(self, entity_id: str, relation_type: Optional[str] = None) -> List[Dict[str, str]]:
        clean_id = (entity_id or "").strip()
        if not clean_id:
            return []

        edges: List[Dict[str, str]] = []
        row = self.container.db_service.get_candidate(clean_id)
        if row is not None:
            profile = CandidateProfile.model_validate_json(row["profile_json"])
            for skill in profile.skills:
                edges.append({"source": clean_id, "relation": "HAS_SKILL", "target": skill})
            for exp in profile.experience:
                if exp.title:
                    edges.append({"source": clean_id, "relation": "HAS_EXPERIENCE", "target": exp.title})

            history = self.container.retrieval_service.get_candidate_screening_history(clean_id)
            for h in history:
                edges.append({"source": clean_id, "relation": "APPLIED_FOR", "target": h["job_id"]})
                edges.append({"source": clean_id, "relation": "HAS_SCREENING_RESULT", "target": h["evaluation_id"]})

        if relation_type:
            edges = [e for e in edges if e["relation"] == relation_type]
        return edges


_memory_adapter = Mem0MemoryAdapter()


def _get_container() -> ServiceContainer:
    return get_services()


def _get_retriever() -> ResumeRetriever:
    return ResumeRetriever(vector_store=VectorStore(), embedding_service=EmbeddingService())


@knowledge_mcp.tool()
def search_resume_knowledge(
    query: str,
    candidate_id: Optional[str] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Search resume chunks using existing ChromaDB ResumeRetriever with candidate isolation."""
    clean_q = (query or "").strip()
    if not clean_q:
        return {"error": "query is required.", "evidence": []}

    try:
        retriever = _get_retriever()
        chunks = retriever.retrieve(query=clean_q, candidate_id=candidate_id, top_k=top_k)
        return {
            "count": len(chunks),
            "evidence": [
                {
                    "candidate_id": c.candidate_id,
                    "source_file": c.source_filename,
                    "page_number": c.page_number,
                    "quote": c.chunk_text,
                    "relevance_score": round(c.relevance_score, 4),
                }
                for c in chunks
            ],
        }
    except Exception as exc:
        logger.error("search_resume_knowledge failed: %s", exc)
        return {"error": "Knowledge retrieval failed.", "evidence": []}


@knowledge_mcp.tool()
def retrieve_candidate_evidence(
    candidate_id: str,
    query: str = "skills experience projects",
    top_k: int = 3,
) -> Dict[str, Any]:
    """Retrieve supporting resume passages strictly scoped to a single candidate_id."""
    clean_cid = (candidate_id or "").strip()
    if not clean_cid:
        return {"error": "candidate_id is required.", "evidence": []}
    return search_resume_knowledge(query=query, candidate_id=clean_cid, top_k=top_k)


@knowledge_mcp.tool()
def verify_candidate_information(
    candidate_id: str,
    field: str,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify email, phone, skills, or experience against persisted SQLite records.
    Enforces HR authorization for email and phone.
    """
    clean_cid = (candidate_id or "").strip()
    clean_field = (field or "").strip().lower()
    if not clean_cid or clean_field not in {"email", "phone", "skills", "experience"}:
        return {"status": "INVALID_INPUT", "error": "Valid candidate_id and field (email|phone|skills|experience) required."}

    container = _get_container()
    row = container.db_service.get_candidate(clean_cid)
    if row is None:
        return {"status": "MISSING", "error": "Candidate not found."}

    if clean_field in {"email", "phone"}:
        try:
            auth_ctx = require_hr_auth(get_auth_context(x_user_id=user_id, x_user_role=user_role))
            contact = container.retrieval_service.get_candidate_contact_details(clean_cid, auth_context=auth_ctx)
        except (HTTPException, PermissionError):
            return {"status": "UNAUTHORIZED", "error": "Authenticated HR role required."}

        val = contact.get(clean_field) if contact else None
        if not val or val == "Unavailable":
            return {"status": "MISSING", "field": clean_field, "source_file": row["source_filename"]}
        return {"status": "VERIFIED", "field": clean_field, "value": val, "source_file": row["source_filename"]}

    profile = container.retrieval_service.get_candidate_profile(clean_cid)
    val = profile.get(clean_field) if profile else None
    if not val:
        return {"status": "MISSING", "field": clean_field, "source_file": row["source_filename"]}
    return {"status": "VERIFIED", "field": clean_field, "value": val, "source_file": row["source_filename"]}


@knowledge_mcp.tool()
def search_knowledge_relationships(
    entity_id: str,
    relation_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Query candidate/job/skill relationships synchronized from SQLite."""
    clean_id = (entity_id or "").strip()
    if not clean_id:
        return {"error": "entity_id is required.", "relationships": []}
    adapter = KnowledgeGraphAdapter(_get_container())
    rels = adapter.query_relationships(clean_id, relation_type=relation_type)
    return {"entity_id": clean_id, "count": len(rels), "relationships": rels}


@knowledge_mcp.tool()
def retrieve_conversation_context(user_id: str, session_id: str) -> Dict[str, Any]:
    """Retrieve user/session-isolated non-PII conversation context."""
    if not (user_id or "").strip() or not (session_id or "").strip():
        return {"error": "user_id and session_id are required.", "context": []}
    return {"context": _memory_adapter.get(user_id.strip(), session_id.strip())}


if __name__ == "__main__":
    knowledge_mcp.run(transport="stdio")

