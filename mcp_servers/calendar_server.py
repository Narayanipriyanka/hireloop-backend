"""
Phase 4.7: Google Calendar & Google Meet MCP Server (mcp 2.3.0).
Enforces require_hr_auth on every tool, verifies candidate email against
original resume evidence via ResumeRetriever, and requires explicit HR
approval before creating any Google Calendar event or Meet link.
"""
import logging
import re
from typing import Any, Dict, Optional

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer

from api.dependencies import ServiceContainer, get_auth_context, get_services, require_hr_auth
from rag.embedding_service import EmbeddingService
from rag.retriever import ResumeRetriever
from rag.vector_store import VectorStore
from services.google_calendar_service import GoogleCalendarService

logger = logging.getLogger("mcp_servers.calendar")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

calendar_mcp = MCPServer("calendar-mcp")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")


def _get_container() -> ServiceContainer:
    return get_services()


def _get_calendar_service(user_id: Optional[str] = None) -> GoogleCalendarService:
    return GoogleCalendarService(db_service=_get_container().db_service, user_id=user_id)


def _get_retriever() -> ResumeRetriever:
    return ResumeRetriever(vector_store=VectorStore(), embedding_service=EmbeddingService())


def _authorize(user_id: Optional[str], user_role: Optional[str]):
    return require_hr_auth(get_auth_context(x_user_id=user_id, x_user_role=user_role))


@calendar_mcp.tool()
def check_calendar_availability(
    start_datetime: str,
    end_datetime: str,
    timezone: str,
    calendar_id: str = "primary",
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Check Google Calendar FreeBusy availability for an authenticated HR user."""
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "available": False, "error": "Unauthorized: HR authentication required."}

    try:
        svc = _get_calendar_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
        res = svc.check_availability(start_datetime, end_datetime, timezone, calendar_id=calendar_id)
        return {"authorized": True, **res.model_dump()}
    except ValueError as exc:
        return {"authorized": True, "available": False, "error": str(exc)}


@calendar_mcp.tool()
def get_calendar_events(
    start_datetime: str,
    end_datetime: str,
    calendar_id: str = "primary",
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve minimal scheduling events from an authorized Google Calendar."""
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "events": [], "error": "Unauthorized: HR authentication required."}

    svc = _get_calendar_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
    return {"authorized": True, **svc.get_events(start_datetime, end_datetime, calendar_id=calendar_id)}


@calendar_mcp.tool()
def prepare_interview_event(
    candidate_id: str,
    candidate_name: str,
    start_datetime: str,
    duration_minutes: int,
    timezone: str,
    calendar_id: str = "primary",
    title: Optional[str] = None,
    operation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify candidate email from original resume evidence (ChromaDB),
    check calendar availability, and persist a PENDING_HUMAN_APPROVAL proposal.
    """
    try:
        auth_ctx = _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    clean_cid = (candidate_id or "").strip()
    if not clean_cid:
        return {"authorized": True, "error": "candidate_id is required."}

    # Retrieve and verify email from candidate-isolated resume evidence
    retriever = _get_retriever()
    verified_email = None
    source_file = None
    source_page = None
    try:
        chunks = retriever.retrieve(query="email contact", candidate_id=clean_cid, top_k=5)
        for ch in chunks:
            if ch.candidate_id != clean_cid:
                continue
            match = _EMAIL_RE.search(ch.chunk_text)
            if match:
                verified_email = match.group(0)
                source_file = ch.source_filename
                source_page = ch.page_number
                break
    except Exception:
        try:
            res = retriever.vector_store.collection.get(
                where={"candidate_id": clean_cid},
                include=["documents", "metadatas"],
            )
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for doc, meta in zip(docs, metas):
                match = _EMAIL_RE.search(doc or "")
                if match:
                    verified_email = match.group(0)
                    source_file = (meta or {}).get("source_filename")
                    source_page = (meta or {}).get("page_number")
                    break
        except Exception:
            pass

    if not verified_email or not source_file:
        return {
            "authorized": True,
            "error": "Candidate email could not be verified from original resume evidence.",
        }

    try:
        svc = _get_calendar_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
        proposal = svc.prepare_interview_proposal(
            candidate_id=clean_cid,
            candidate_name=candidate_name,
            verified_candidate_email=verified_email,
            source_filename=source_file,
            source_page=source_page,
            interviewer_id=auth_ctx.user_id,
            start_datetime=start_datetime,
            duration_minutes=duration_minutes,
            timezone=timezone,
            calendar_id=calendar_id,
            title=title,
            operation_id=operation_id,
        )
        return {"authorized": True, "proposal": proposal.model_dump()}
    except Exception as exc:
        return {"authorized": True, "error": str(exc)}


@calendar_mcp.tool()
def create_interview_event(
    proposal_id: str,
    approval_ref: Optional[str],
    operation_id: str,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create a Google Calendar event with Google Meet link ONLY after explicit HR approval.
    """
    try:
        auth_ctx = _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    try:
        svc = _get_calendar_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
        result = svc.create_interview_event(
            proposal_id=proposal_id,
            approval_ref=approval_ref or "",
            operation_id=operation_id,
            interviewer_id=auth_ctx.user_id,
        )
        return {"authorized": True, **result.model_dump()}
    except Exception as exc:
        return {"authorized": True, "status": "REJECTED", "error": str(exc)}


@calendar_mcp.tool()
def get_interview_event_status(
    event_id: str,
    calendar_id: str = "primary",
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify an existing Google Calendar event and its Google Meet link."""
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "exists": False, "error": "Unauthorized: HR authentication required."}

    svc = _get_calendar_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
    res = svc.get_event_status(event_id=event_id, calendar_id=calendar_id)
    return {"authorized": True, **res.model_dump()}


if __name__ == "__main__":
    calendar_mcp.run(transport="stdio")

