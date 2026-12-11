"""
Phase 4.3: Recruitment MCP Server using the official Python MCP SDK (mcp 2.3.0).
Reuses existing Phase 1 & Phase 2 services without duplicating business logic.
Enforces strict HR authorization for PII and never fabricates missing data.
"""
import logging
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from api.dependencies import ServiceContainer, get_auth_context, get_services, require_hr_auth

logger = logging.getLogger("mcp_servers.recruitment")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

recruitment_mcp = MCPServer("recruitment-mcp")


def _get_container(services: Optional[ServiceContainer] = None) -> ServiceContainer:
    return services or get_services()


@recruitment_mcp.tool()
def search_candidates(
    name: Optional[str] = None,
    skills: Optional[List[str]] = None,
    experience: Optional[str] = None,
    min_score: Optional[float] = None,
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Search candidates using structured SQLite filters (no PII returned)."""
    container = _get_container()
    results = container.search_service.combined_search(
        name=name,
        skills=skills,
        experience=experience,
        min_score=min_score,
        job_id=job_id,
    )
    return {"count": len(results), "candidates": results}


@recruitment_mcp.tool()
def get_candidate_profile(
    candidate_id: str,
    requested_fields: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Retrieve permitted non-PII profile fields for a candidate."""
    clean_id = (candidate_id or "").strip()
    if not clean_id:
        return {"error": "candidate_id is required.", "profile": None}

    container = _get_container()
    profile = container.retrieval_service.get_candidate_profile(clean_id)
    if profile is None:
        return {"error": "Candidate not found.", "profile": None}

    if requested_fields:
        allowed = set(requested_fields) | {"candidate_id", "full_name", "source_filename"}
        filtered = {k: v for k, v in profile.items() if k in allowed}
        return {"profile": filtered}
    return {"profile": profile}


@recruitment_mcp.tool()
def get_candidate_contact(
    candidate_id: str,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieve candidate email and phone for authenticated HR users only.
    Never creates fake authentication identities or exposes PII to unauthorized callers.
    """
    clean_id = (candidate_id or "").strip()
    if not clean_id:
        return {"error": "candidate_id is required.", "authorized": False}

    try:
        auth_ctx = require_hr_auth(get_auth_context(x_user_id=user_id, x_user_role=user_role))
    except HTTPException:
        return {
            "error": "Unauthorized: Authenticated HR role required to access candidate contact details.",
            "authorized": False,
        }

    container = _get_container()
    try:
        contact = container.retrieval_service.get_candidate_contact_details(clean_id, auth_context=auth_ctx)
    except PermissionError:
        return {
            "error": "Unauthorized: Insufficient permissions.",
            "authorized": False,
        }

    if contact is None:
        return {"error": "Candidate not found.", "authorized": True, "contact": None}

    row = container.db_service.get_candidate(clean_id)
    source_file = row["source_filename"] if row else "Unavailable"
    return {
        "authorized": True,
        "candidate_id": clean_id,
        "contact": contact,
        "source_filename": source_file,
        "verified": bool(contact.get("email") != "Unavailable" or contact.get("phone") != "Unavailable"),
    }


@recruitment_mcp.tool()
def list_jobs(limit: int = 50) -> Dict[str, Any]:
    """List existing persisted jobs."""
    if limit < 1 or limit > 200:
        return {"error": "limit must be between 1 and 200.", "jobs": []}
    container = _get_container()
    jobs = container.job_service.list_jobs(limit=limit)
    return {"count": len(jobs), "jobs": jobs}


@recruitment_mcp.tool()
def get_screening_history(
    job_id: Optional[str] = None,
    run_id: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    """Retrieve persisted historical screening runs (read-only; never initiates new screening)."""
    container = _get_container()
    if run_id:
        restored = container.db_service.load_screening_result(run_id.strip())
        if restored is None:
            return {"error": "Screening run not found.", "runs": []}
        return {
            "run_id": restored.run_id,
            "total_resumes_processed": restored.total_resumes_processed,
            "reports": [r.model_dump() for r in restored.reports],
        }
    if job_id:
        runs = container.job_service.get_job_screening_history(job_id.strip())
        return {"count": len(runs), "runs": runs}
    runs = container.db_service.list_screening_runs(limit=limit)
    return {"count": len(runs), "runs": runs}


@recruitment_mcp.tool()
def resolve_candidate_identity(names: List[str]) -> Dict[str, Any]:
    """
    Resolve one or multiple candidate names independently.
    Flags ambiguous or duplicate matches for human clarification.
    """
    if not names:
        return {"error": "At least one candidate name is required.", "resolved": []}

    container = _get_container()
    resolved: List[Dict[str, Any]] = []
    for raw_name in names:
        clean_name = (raw_name or "").strip()
        if not clean_name:
            continue
        matches = container.search_service.search_by_name(clean_name)
        if len(matches) == 0:
            resolved.append({"query": clean_name, "status": "NOT_FOUND", "candidates": []})
        elif len(matches) == 1:
            resolved.append({
                "query": clean_name,
                "status": "RESOLVED",
                "candidate_id": matches[0]["candidate_id"],
                "full_name": matches[0]["full_name"],
            })
        else:
            resolved.append({
                "query": clean_name,
                "status": "AMBIGUOUS",
                "clarification_needed": True,
                "candidates": [
                    {"candidate_id": m["candidate_id"], "full_name": m["full_name"], "source_filename": m["source_filename"]}
                    for m in matches
                ],
            })
    return {"resolved": resolved}


class InterviewScheduleContract(BaseModel):
    """Preparation contract for future Google Calendar / Email MCP integration."""
    candidate_id: str
    job_id: str
    proposed_time: str
    duration_minutes: int = Field(ge=15, le=240)
    timezone: str = Field(default="UTC")
    status: str = Field(default="PENDING_HUMAN_APPROVAL")
    note: str = Field(default="External Calendar/Meet/Email integrations are deferred to a future phase.")


if __name__ == "__main__":
    recruitment_mcp.run(transport="stdio")

