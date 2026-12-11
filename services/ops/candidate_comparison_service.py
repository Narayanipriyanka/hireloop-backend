"""
Candidate Comparison Service:
Compares candidates within the same job and deterministic screening run.
Reuses persisted CandidateEvaluationReport and CandidateProfile records without
recalculating scores or inventing missing information.
"""
from typing import Any, Dict, List, Optional

from schemas.candidate_schema import CandidateProfile
from schemas.evaluation_schema import CandidateEvaluationReport
from services.db_service import DatabaseService


class CandidateComparisonService:
    def __init__(self, db_service: DatabaseService):
        self.db = db_service

    def compare_candidates_for_job(
        self,
        job_id: str,
        candidate_ids: Optional[List[str]] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_job_id = (job_id or "").strip()
        if not clean_job_id:
            raise ValueError("job_id is required for candidate comparison.")

        with self.db.connection() as conn:
            job_row = conn.execute(
                "SELECT job_id, job_title FROM jobs WHERE job_id = ?;",
                (clean_job_id,),
            ).fetchone()
            if job_row is None:
                raise ValueError(f"Job '{clean_job_id}' not found.")

            # Deterministic run selection: use explicit run_id or latest run for this job
            if run_id:
                target_run_id = run_id.strip()
            else:
                latest_run = conn.execute(
                    """
                    SELECT run_id FROM screening_runs
                    WHERE job_id = ?
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    (clean_job_id,),
                ).fetchone()
                if latest_run is None:
                    return {
                        "job_id": clean_job_id,
                        "job_title": job_row["job_title"],
                        "run_id": None,
                        "candidates": [],
                    }
                target_run_id = str(latest_run["run_id"])

            eval_rows = conn.execute(
                """
                SELECT e.candidate_id, e.report_json, c.profile_json, c.source_filename
                FROM evaluations e
                JOIN candidates c ON e.candidate_id = c.candidate_id
                WHERE e.job_id = ? AND e.run_id = ?
                ORDER BY e.overall_match_score DESC;
                """,
                (clean_job_id, target_run_id),
            ).fetchall()

        if candidate_ids is not None:
            requested = {cid.strip() for cid in candidate_ids if cid and cid.strip()}
            found_cids = {r["candidate_id"] for r in eval_rows}
            missing_or_cross_job = requested - found_cids
            if missing_or_cross_job:
                raise ValueError(
                    f"Candidates {sorted(missing_or_cross_job)} do not have evaluations "
                    f"for job '{clean_job_id}' in run '{target_run_id}'."
                )
            eval_rows = [r for r in eval_rows if r["candidate_id"] in requested]

        compared: List[Dict[str, Any]] = []
        for row in eval_rows:
            report = CandidateEvaluationReport.model_validate_json(row["report_json"])
            profile = CandidateProfile.model_validate_json(row["profile_json"])

            evidence_citations = []
            for m in report.matched_requirements + report.partially_matched_requirements:
                for ev in m.evidence:
                    evidence_citations.append({
                        "requirement": m.requirement_name,
                        "quote": ev.quote,
                        "source_file": ev.source_file or row["source_filename"],
                        "page_number": ev.page_number,
                    })

            compared.append({
                "candidate_id": row["candidate_id"],
                "candidate_name": report.candidate_name or "Unavailable",
                "source_filename": report.source_filename or row["source_filename"] or "Unavailable",
                "overall_match_score": report.scores.overall_match_score,
                "mandatory_score": report.scores.mandatory_score,
                "optional_score": report.scores.optional_score,
                "matched_requirements": [m.requirement_name for m in report.matched_requirements],
                "partially_matched_requirements": [p.requirement_name for p in report.partially_matched_requirements],
                "missing_requirements": report.missing_requirements,
                "experience": [f"{e.title} at {e.company}" for e in profile.experience] or ["Unavailable"],
                "education": [f"{ed.degree} ({ed.institution})" for ed in profile.education] or ["Unavailable"],
                "projects": [p.name for p in profile.projects] or ["Unavailable"],
                "strengths": report.strengths or ["Unavailable"],
                "areas_for_review": report.areas_for_review or ["Unavailable"],
                "evidence_citations": evidence_citations,
            })

        return {
            "job_id": clean_job_id,
            "job_title": job_row["job_title"],
            "run_id": target_run_id,
            "candidates": compared,
        }

    def compare_candidates(
        self,
        candidate_ids: List[str],
        job_id: str,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.compare_candidates_for_job(
            job_id=job_id,
            candidate_ids=candidate_ids,
            run_id=run_id,
        )

