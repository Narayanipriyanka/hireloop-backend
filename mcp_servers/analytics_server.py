"""
Phase 4.6: Analytics MCP Server using the official Python MCP SDK (mcp 2.3.0).
Reuses RecruitmentAnalyticsService, JobManagementService, and DatabaseService.
Never recalculates scores or exposes candidate PII.
"""
from collections import Counter
import logging
from typing import Any, Dict, List

from mcp.server.mcpserver import MCPServer

from api.dependencies import ServiceContainer, get_services
from schemas.candidate_schema import CandidateProfile

logger = logging.getLogger("mcp_servers.analytics")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

analytics_mcp = MCPServer("analytics-mcp")


def _get_container() -> ServiceContainer:
    return get_services()


@analytics_mcp.tool()
def get_recruitment_overview() -> Dict[str, Any]:
    """Return aggregate recruitment counts and recent screening activity."""
    container = _get_container()
    summary = container.analytics_service.get_recruitment_summary()
    activity = container.analytics_service.get_screening_activity()
    return {
        "summary": summary,
        "recent_activity": activity[:10],
    }


@analytics_mcp.tool()
def get_job_analytics(job_id: str) -> Dict[str, Any]:
    """Return job details, candidate counts, screening runs, and persisted evaluation stats."""
    clean_jid = (job_id or "").strip()
    if not clean_jid:
        return {"error": "job_id is required."}

    container = _get_container()
    job = container.job_service.get_job(clean_jid)
    if job is None:
        return {"error": "Job not found."}

    runs = container.job_service.get_job_screening_history(clean_jid)
    evals = container.job_service.get_job_candidates(clean_jid)
    distinct_cands = len({e["candidate_id"] for e in evals})
    avg_score = round(sum(float(e["overall_match_score"]) for e in evals) / len(evals), 2) if evals else 0.0

    return {
        "job_id": clean_jid,
        "job_title": job["job_title"],
        "unique_candidates": distinct_cands,
        "total_evaluations": len(evals),
        "total_screening_runs": len(runs),
        "average_match_score": avg_score,
        "screening_runs": runs,
    }


@analytics_mcp.tool()
def get_screening_analytics() -> Dict[str, Any]:
    """Return screening run statistics, activity over time, and score distribution."""
    container = _get_container()
    return {
        "screening_statistics": container.analytics_service.get_screening_statistics(),
        "score_distribution": container.analytics_service.get_candidate_score_distribution(),
        "activity_over_time": container.analytics_service.get_screening_activity(),
    }


@analytics_mcp.tool()
def get_candidate_skill_analytics(top_n: int = 10) -> Dict[str, Any]:
    """Return most frequent skills from persisted CandidateProfile records (no inferred skills)."""
    if top_n < 1 or top_n > 100:
        return {"error": "top_n must be between 1 and 100.", "skills": []}

    container = _get_container()
    counter: Counter = Counter()
    total_candidates = 0
    with container.db_service.connection() as conn:
        rows = conn.execute("SELECT profile_json FROM candidates;").fetchall()
        total_candidates = len(rows)
        for row in rows:
            profile = CandidateProfile.model_validate_json(row["profile_json"])
            for skill in set(s.strip() for s in profile.skills if s and s.strip()):
                counter[skill] += 1

    return {
        "total_candidates": total_candidates,
        "top_skills": [{"skill": k, "candidate_count": v} for k, v in counter.most_common(top_n)],
    }


@analytics_mcp.tool()
def get_recruitment_activity(limit: int = 20) -> Dict[str, Any]:
    """Return recent job creation, candidate ingestion (non-PII), and screening activity."""
    if limit < 1 or limit > 100:
        return {"error": "limit must be between 1 and 100."}

    container = _get_container()
    with container.db_service.connection() as conn:
        jobs = [dict(r) for r in conn.execute(
            "SELECT job_id, job_title, created_at FROM jobs ORDER BY created_at DESC LIMIT ?;", (limit,)
        ).fetchall()]
        cands = [dict(r) for r in conn.execute(
            "SELECT candidate_id, source_filename, created_at FROM candidates ORDER BY created_at DESC LIMIT ?;", (limit,)
        ).fetchall()]
        runs = [dict(r) for r in conn.execute(
            "SELECT run_id, job_id, total_resumes_processed, status, created_at FROM screening_runs ORDER BY created_at DESC LIMIT ?;", (limit,)
        ).fetchall()]

    return {
        "recent_jobs": jobs,
        "recent_candidates": cands,
        "recent_screening_runs": runs,
    }


@analytics_mcp.tool()
def compare_job_analytics(job_ids: List[str]) -> Dict[str, Any]:
    """Compare persisted analytics across multiple validated job IDs."""
    if not job_ids or len(job_ids) < 2:
        return {"error": "At least two job_ids are required for comparison.", "jobs": []}

    compared: List[Dict[str, Any]] = []
    for jid in job_ids:
        res = get_job_analytics(jid)
        if "error" in res:
            return {"error": f"Invalid job_id '{jid}': {res['error']}", "jobs": []}
        compared.append({
            "job_id": res["job_id"],
            "job_title": res["job_title"],
            "unique_candidates": res["unique_candidates"],
            "total_evaluations": res["total_evaluations"],
            "total_screening_runs": res["total_screening_runs"],
            "average_match_score": res["average_match_score"],
        })
    return {"jobs": compared}


if __name__ == "__main__":
    analytics_mcp.run(transport="stdio")

