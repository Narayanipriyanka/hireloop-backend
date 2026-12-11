"""
Phase 4.3: Recruitment MCP Server Unit Tests.
Uses temporary SQLite databases and synchronous unittest.TestCase (no live Ollama).
"""
from pathlib import Path
import tempfile
import unittest

from api.dependencies import ServiceContainer
import mcp_servers.recruitment_server as rec_srv
from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.evaluation_schema import CandidateEvaluationReport, ScoreBreakdown
from schemas.job_schema import JobDescription, JobRequirement
from services.db_service import DatabaseService


class TestRecruitmentMCP(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_rec_mcp.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        jd = JobDescription(
            job_title="Junior Java Developer",
            mandatory_requirements=[JobRequirement(name="Java", is_mandatory=True)],
        )
        p1 = CandidateProfile(
            contact_info=ContactInfo(full_name="Arjun Rao", email="arjun@example.com", phone="+91-90000-10001"),
            skills=["Java", "Spring Boot"],
        )
        p2 = CandidateProfile(
            contact_info=ContactInfo(full_name="Arjun Sharma", email="arjun.s@example.com"),
            skills=["Python"],
        )
        r1 = CandidateEvaluationReport(
            candidate_id="cand_arjun_1",
            source_filename="arjun_rao.pdf",
            candidate_name="Arjun Rao",
            job_title="Junior Java Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=94.0),
        )
        r2 = CandidateEvaluationReport(
            candidate_id="cand_arjun_2",
            source_filename="arjun_sharma.pdf",
            candidate_name="Arjun Sharma",
            job_title="Junior Java Developer",
            scores=ScoreBreakdown(mandatory_score=0.0, optional_score=0.0, overall_match_score=20.0),
        )
        self.run_id = self.db.save_screening_bundle(
            operation_id="op-mcp-1",
            jd_raw_text="Junior Java Developer JD",
            job_desc=jd,
            candidate_records=[
                {"candidate_id": "cand_arjun_1", "content_hash": "h1", "source_filename": "arjun_rao.pdf", "profile": p1},
                {"candidate_id": "cand_arjun_2", "content_hash": "h2", "source_filename": "arjun_sharma.pdf", "profile": p2},
            ],
            reports=[r1, r2],
            total_resumes_processed=2,
            duplicates_skipped=0,
            execution_duration_seconds=1.0,
            errors={},
            execution_logs=[],
        )

        self._orig_get_services = rec_srv.get_services
        self.container = ServiceContainer(db_service=self.db)
        rec_srv.get_services = lambda: self.container

    def tearDown(self):
        rec_srv.get_services = self._orig_get_services
        self.tmp_dir.cleanup()

    def test_tools_registered(self):
        names = [t.name for t in rec_srv.recruitment_mcp._tool_manager.list_tools()]
        for expected in [
            "search_candidates",
            "get_candidate_profile",
            "get_candidate_contact",
            "list_jobs",
            "get_screening_history",
            "resolve_candidate_identity",
        ]:
            self.assertIn(expected, names)

    def test_search_profile_and_identity_resolution(self):
        res = rec_srv.search_candidates(skills=["Java"])
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["candidates"][0]["candidate_id"], "cand_arjun_1")

        prof = rec_srv.get_candidate_profile("cand_arjun_1", requested_fields=["skills"])
        self.assertEqual(prof["profile"]["skills"], ["Java", "Spring Boot"])
        self.assertNotIn("email", prof["profile"])

        # Ambiguous name "Arjun" -> requires clarification
        ambig = rec_srv.resolve_candidate_identity(["Arjun", "Unknown Person"])
        self.assertEqual(ambig["resolved"][0]["status"], "AMBIGUOUS")
        self.assertTrue(ambig["resolved"][0]["clarification_needed"])
        self.assertEqual(ambig["resolved"][1]["status"], "NOT_FOUND")

    def test_contact_authorization_and_missing_fields(self):
        unauth = rec_srv.get_candidate_contact("cand_arjun_1", user_id=None, user_role=None)
        self.assertFalse(unauth["authorized"])
        self.assertNotIn("contact", unauth)

        guest = rec_srv.get_candidate_contact("cand_arjun_1", user_id="u1", user_role="GUEST")
        self.assertFalse(guest["authorized"])

        auth = rec_srv.get_candidate_contact("cand_arjun_1", user_id="hr1", user_role="HR_RECRUITER")
        self.assertTrue(auth["authorized"])
        self.assertEqual(auth["contact"]["phone"], "+91-90000-10001")
        self.assertEqual(auth["source_filename"], "arjun_rao.pdf")
        self.assertTrue(auth["verified"])

        # Missing phone for cand_arjun_2 -> Unavailable (not fabricated)
        auth2 = rec_srv.get_candidate_contact("cand_arjun_2", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(auth2["contact"]["phone"], "Unavailable")

    def test_jobs_and_screening_history_readonly(self):
        jobs = rec_srv.list_jobs()
        self.assertEqual(jobs["count"], 1)

        hist = rec_srv.get_screening_history(run_id=self.run_id)
        self.assertEqual(hist["run_id"], self.run_id)
        self.assertEqual(len(hist["reports"]), 2)

        bad_limit = rec_srv.list_jobs(limit=999)
        self.assertIn("error", bad_limit)


if __name__ == "__main__":
    unittest.main()

