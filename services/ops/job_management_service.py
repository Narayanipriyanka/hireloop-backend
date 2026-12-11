"""
Job Management Service:
Provides read access to persisted jobs, extracted requirements,
screening runs, and evaluated candidates.
"""
from typing import Any, Dict, List, Optional

from schemas.job_schema import JobDescription
from services.db_service import DatabaseService


class JobManagementService:
    def __init__(self, db_service: DatabaseService):
        self.db = db_service

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT job_id, job_title, department, experience_level, created_at
                FROM jobs
                ORDER BY created_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        clean_id = (job_id or "").strip()
        if not clean_id:
            return None
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?;",
                (clean_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_job_requirements(self, job_id: str) -> Optional[Dict[str, Any]]:
        job_row = self.get_job(job_id)
        if job_row is None:
            return None
        jd = JobDescription.model_validate_json(job_row["structured_json"])
        return {
            "job_id": job_row["job_id"],
            "job_title": jd.job_title,
            "mandatory_requirements": [r.model_dump() for r in jd.mandatory_requirements],
            "optional_requirements": [r.model_dump() for r in jd.optional_requirements],
        }

    def get_job_screening_history(self, job_id: str) -> List[Dict[str, Any]]:
        clean_id = (job_id or "").strip()
        if not clean_id:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT run_id, idempotency_key, total_resumes_processed,
                       duplicates_skipped, execution_duration_seconds, status, created_at
                FROM screening_runs
                WHERE job_id = ?
                ORDER BY created_at DESC;
                """,
                (clean_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_job_candidates(self, job_id: str) -> List[Dict[str, Any]]:
        clean_id = (job_id or "").strip()
        if not clean_id:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT e.evaluation_id, e.run_id, e.candidate_id, c.full_name,
                       c.source_filename, e.mandatory_score, e.optional_score,
                       e.overall_match_score, e.created_at
                FROM evaluations e
                JOIN candidates c ON e.candidate_id = c.candidate_id
                WHERE e.job_id = ?
                ORDER BY e.overall_match_score DESC;
                """,
                (clean_id,),
            ).fetchall()
            return [dict(r) for r in rows]

