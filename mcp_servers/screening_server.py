"""
Phase 4.4: Screening MCP Server using the official Python MCP SDK (mcp 2.3.0).
Exposes existing AI Resume Screening capabilities without duplicating
screening, scoring, or database logic.
"""
import logging
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer

from api.dependencies import ServiceContainer, get_auth_context, get_services, require_hr_auth
from services.screening_service import ScreeningService

logger = logging.getLogger("mcp_servers.screening")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

screening_mcp = MCPServer("screening-mcp")


def _get_container() -> ServiceContainer:
    return get_services()


def _get_screening_service() -> ScreeningService:
    container = _get_container()
    return ScreeningService(db_service=container.db_service)


@screening_mcp.tool()
def analyze_job_description(job_description_text: str) -> Dict[str, Any]:
    """Analyze a job description using JobRequirementAgent without creating duplicate job records."""
    clean = (job_description_text or "").strip()
    if not clean:
        return {"error": "job_description_text must be non-empty.", "job_description": None}
    try:
        svc = _get_screening_service()
        jd = svc.job_agent.analyze(clean)
        return {"job_description": jd.model_dump()}
    except Exception as exc:
        logger.error("analyze_job_description failed: %s", exc)
        return {"error": "Failed to analyze job description.", "job_description": None}


@screening_mcp.tool()
def screen_candidates(
    job_description_text: str,
    resume_inputs: List[Dict[str, Any]],
    jd_filename: str = "job_description.txt",
    operation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute existing ScreeningService workflow for an authorized HR user.
    Preserves idempotency via operation_id and existing 70/30 scoring formula.
    """
    try:
        require_hr_auth(get_auth_context(x_user_id=user_id, x_user_role=user_role))
    except HTTPException:
        return {
            "authorized": False,
            "error": "Unauthorized: Authenticated HR role required to run screening.",
        }

    if not (job_description_text or "").strip() or not resume_inputs:
        return {
            "authorized": True,
            "error": "Both job_description_text and resume_inputs are required.",
        }

    try:
        svc = _get_screening_service()
        result = svc.screen_resumes(
            job_description_input=job_description_text,
            resume_inputs=resume_inputs,
            jd_filename=jd_filename,
            operation_id=operation_id,
        )
        return {
            "authorized": True,
            "run_id": result.run_id,
            "operation_id": result.operation_id,
            "total_resumes_processed": result.total_resumes_processed,
            "duplicates_skipped": result.duplicates_skipped,
            "reports": [r.model_dump() for r in result.reports],
            "errors": result.errors,
        }
    except Exception as exc:
        logger.error("screen_candidates failed: %s", exc)
        return {"authorized": True, "error": "Screening execution failed."}


@screening_mcp.tool()
def get_candidate_screening_result(
    candidate_id: str,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve a candidate's persisted screening result without rerunning screening."""
    clean_cid = (candidate_id or "").strip()
    if not clean_cid:
        return {"error": "candidate_id is required.", "result": None}

    container = _get_container()
    report = container.retrieval_service.get_candidate_evaluation(clean_cid, run_id=run_id)
    if report is None:
        return {"error": "Screening result not found.", "result": None}

    return {"result": report.model_dump()}


@screening_mcp.tool()
def compare_candidate_screening_results(
    job_id: str,
    candidate_ids: Optional[List[str]] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare persisted screening results for candidates against the same job."""
    clean_jid = (job_id or "").strip()
    if not clean_jid:
        return {"error": "job_id is required.", "candidates": []}

    container = _get_container()
    try:
        return container.comparison_service.compare_candidates_for_job(
            job_id=clean_jid,
            candidate_ids=candidate_ids,
            run_id=run_id,
        )
    except ValueError as exc:
        return {"error": str(exc), "candidates": []}


@screening_mcp.tool()
def get_job_screening_summary(job_id: str) -> Dict[str, Any]:
    """Return persisted screening summary, candidate counts, and run history for a job."""
    clean_jid = (job_id or "").strip()
    if not clean_jid:
        return {"error": "job_id is required."}

    container = _get_container()
    job = container.job_service.get_job(clean_jid)
    if job is None:
        return {"error": "Job not found."}

    candidates = container.job_service.get_job_candidates(clean_jid)
    history = container.job_service.get_job_screening_history(clean_jid)
    return {
        "job_id": clean_jid,
        "job_title": job["job_title"],
        "total_evaluations": len(candidates),
        "screening_runs": history,
        "candidates": candidates,
    }


@screening_mcp.tool()
def explain_candidate_score(
    candidate_id: str,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Explain how a candidate's persisted screening score was calculated
    using the canonical 70% mandatory / 30% optional weighting.
    """
    clean_cid = (candidate_id or "").strip()
    if not clean_cid:
        return {"error": "candidate_id is required."}

    container = _get_container()
    report = container.retrieval_service.get_candidate_evaluation(clean_cid, run_id=run_id)
    if report is None:
        return {"error": "Evaluation not found for candidate."}

    return {
        "candidate_id": clean_cid,
        "candidate_name": report.candidate_name,
        "job_title": report.job_title,
        "formula": "Overall = 70% Mandatory + 30% Optional (Matched=1.0, Partial=0.5, Missing=0.0)",
        "scores": report.scores.model_dump(),
        "matched_requirements": [m.requirement_name for m in report.matched_requirements],
        "partially_matched_requirements": [p.requirement_name for p in report.partially_matched_requirements],
        "missing_requirements": report.missing_requirements,
    }


if __name__ == "__main__":
    screening_mcp.run(transport="stdio")

