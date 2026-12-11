"""
Candidate Retrieval Service:
Retrieves candidate profiles, screening history, and evaluations.
Enforces strict PII protection: contact details are never returned without
a trusted, authenticated HR AuthContext.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from schemas.candidate_schema import CandidateProfile
from schemas.evaluation_schema import CandidateEvaluationReport
from services.db_service import DatabaseService


@dataclass(frozen=True)
class AuthContext:
    """Trusted authorization context supplied by an authentication layer."""
    user_id: str
    role: str
    is_authenticated: bool = False
    email: Optional[str] = None
    email_verified: bool = False
    tenant_id: Optional[str] = None
    expires_at: Optional[float] = None


class CandidateRetrievalService:
    ALLOWED_HR_ROLES = {"HR_ADMIN", "HR_RECRUITER"}

    def __init__(self, db_service: DatabaseService):
        self.db = db_service

    def get_candidate_profile(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        clean_id = (candidate_id or "").strip()
        if not clean_id:
            return None

        row = self.db.get_candidate(clean_id)
        if row is None:
            return None

        profile = CandidateProfile.model_validate_json(row["profile_json"])
        return {
            "candidate_id": row["candidate_id"],
            "full_name": row["full_name"] or profile.contact_info.full_name or "Unknown",
            "source_filename": row["source_filename"],
            "skills": profile.skills,
            "education": [e.model_dump() for e in profile.education],
            "experience": [e.model_dump() for e in profile.experience],
            "projects": [p.model_dump() for p in profile.projects],
            "certifications": profile.certifications,
            "raw_summary": profile.raw_summary,
            "created_at": row["created_at"],
        }

    def get_candidate_screening_history(self, candidate_id: str) -> List[Dict[str, Any]]:
        clean_id = (candidate_id or "").strip()
        if not clean_id:
            return []

        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT e.evaluation_id, e.run_id, e.job_id, j.job_title,
                       e.mandatory_score, e.optional_score, e.overall_match_score,
                       e.created_at
                FROM evaluations e
                JOIN jobs j ON e.job_id = j.job_id
                WHERE e.candidate_id = ?
                ORDER BY e.created_at DESC;
                """,
                (clean_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_candidate_evaluation(
        self,
        candidate_id: str,
        run_id: Optional[str] = None,
    ) -> Optional[CandidateEvaluationReport]:
        clean_cid = (candidate_id or "").strip()
        if not clean_cid:
            return None

        with self.db.connection() as conn:
            if run_id:
                row = conn.execute(
                    "SELECT report_json FROM evaluations WHERE candidate_id = ? AND run_id = ?;",
                    (clean_cid, run_id.strip()),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT report_json FROM evaluations WHERE candidate_id = ? ORDER BY created_at DESC LIMIT 1;",
                    (clean_cid,),
                ).fetchone()

            if row is None:
                return None
            return CandidateEvaluationReport.model_validate_json(row["report_json"])

    def get_candidate_contact_details(
        self,
        candidate_id: str,
        auth_context: Optional[AuthContext] = None,
    ) -> Optional[Dict[str, Any]]:
        if (
            auth_context is None
            or not auth_context.is_authenticated
            or auth_context.role not in self.ALLOWED_HR_ROLES
        ):
            raise PermissionError(
                "Unauthorized: Authenticated HR role required to access candidate contact details."
            )

        clean_id = (candidate_id or "").strip()
        if not clean_id:
            return None

        row = self.db.get_candidate(clean_id)
        if row is None:
            return None

        profile = CandidateProfile.model_validate_json(row["profile_json"])
        return {
            "candidate_id": row["candidate_id"],
            "full_name": row["full_name"] or profile.contact_info.full_name or "Unavailable",
            "email": row["email"] or profile.contact_info.email or "Unavailable",
            "phone": row["phone"] or profile.contact_info.phone or "Unavailable",
            "location": row["location"] or profile.contact_info.location or "Unavailable",
            "linkedin": profile.contact_info.linkedin or "Unavailable",
            "github": profile.contact_info.github or "Unavailable",
        }

