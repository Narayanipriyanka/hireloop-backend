"""
Direct-endpoint unit tests for Phase 4.1: FastAPI REST Foundation.
Note: These are endpoint unit tests calling FastAPI handler functions directly
with controlled test dependencies and a temporary SQLite database. They do NOT
validate HTTP/ASGI transport (which deadlocks in Starlette TestClient on Python 3.14.5).
"""
from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException

from api.dependencies import ServiceContainer, get_auth_context, require_hr_auth
from api.main import (
    analytics_summary,
    compare_job_candidates,
    get_candidate_contact,
    get_candidate_profile,
    health_check,
    list_jobs,
    search_candidates,
)
from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.evaluation_schema import CandidateEvaluationReport, ScoreBreakdown
from schemas.job_schema import JobDescription, JobRequirement
from services.db_service import DatabaseService


class TestFastAPIFoundation(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_api.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        jd = JobDescription(
            job_title="Python Developer",
            mandatory_requirements=[JobRequirement(name="Python", is_mandatory=True)],
        )
        p1 = CandidateProfile(
            contact_info=ContactInfo(full_name="Arjun Rao", email="arjun@example.com", phone="+91-90000-10001"),
            skills=["Python", "FastAPI"],
        )
        r1 = CandidateEvaluationReport(
            candidate_id="cand_1",
            source_filename="arjun.pdf",
            candidate_name="Arjun Rao",
            job_title="Python Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=90.0),
        )
        self.run_id = self.db.save_screening_bundle(
            operation_id="op-api-1",
            jd_raw_text="Python Developer JD",
            job_desc=jd,
            candidate_records=[
                {"candidate_id": "cand_1", "content_hash": "h1", "source_filename": "arjun.pdf", "profile": p1}
            ],
            reports=[r1],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.0,
            errors={},
            execution_logs=[],
        )
        self.services = ServiceContainer(db_service=self.db)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_health_search_profile_and_analytics(self):
        self.assertEqual(health_check(), {"status": "ok"})

        search = search_candidates(
            name=None, skills="Python", experience=None, min_score=None, job_id=None, services=self.services
        )
        self.assertEqual(search["count"], 1)
        self.assertEqual(search["candidates"][0]["candidate_id"], "cand_1")

        prof = get_candidate_profile("cand_1", services=self.services)
        self.assertEqual(prof["full_name"], "Arjun Rao")
        self.assertNotIn("email", prof)

        with self.assertRaises(HTTPException) as ctx:
            get_candidate_profile("missing_id", services=self.services)
        self.assertEqual(ctx.exception.status_code, 404)

        summary = analytics_summary(services=self.services)
        self.assertEqual(summary["unique_candidates"], 1)

    def test_jobs_and_comparison_endpoints(self):
        jobs_res = list_jobs(limit=50, services=self.services)
        self.assertEqual(jobs_res["count"], 1)
        job_id = jobs_res["jobs"][0]["job_id"]

        comp = compare_job_candidates(job_id=job_id, run_id=self.run_id, services=self.services)
        self.assertEqual(comp["candidates"][0]["candidate_id"], "cand_1")
        self.assertEqual(comp["candidates"][0]["overall_match_score"], 90.0)

        with self.assertRaises(HTTPException) as ctx:
            compare_job_candidates(job_id="nonexistent", run_id=None, services=self.services)
        self.assertEqual(ctx.exception.status_code, 404)

    def test_require_hr_auth_and_contact_endpoint(self):
        # Missing auth -> 403
        with self.assertRaises(HTTPException) as ctx_none:
            require_hr_auth(auth_context=None)
        self.assertEqual(ctx_none.exception.status_code, 403)

        # Non-HR role -> 403
        guest_ctx = get_auth_context(x_user_id="u1", x_user_role="GUEST")
        with self.assertRaises(HTTPException) as ctx_guest:
            require_hr_auth(auth_context=guest_ctx)
        self.assertEqual(ctx_guest.exception.status_code, 403)

        # Valid HR role -> succeeds and returns contact
        hr_ctx = require_hr_auth(auth_context=get_auth_context(x_user_id="hr1", x_user_role="HR_RECRUITER"))
        contact = get_candidate_contact("cand_1", auth_context=hr_ctx, services=self.services)
        self.assertEqual(contact["phone"], "+91-90000-10001")


if __name__ == "__main__":
    unittest.main()
