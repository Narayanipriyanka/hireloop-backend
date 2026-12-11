"""
Phase 4.6: Analytics MCP Server Unit Tests.
Uses temporary SQLite databases and synchronous unittest.TestCase (no live Ollama).
"""
from pathlib import Path
import tempfile
import unittest

from api.dependencies import ServiceContainer
import mcp_servers.analytics_server as ana_srv
from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.evaluation_schema import CandidateEvaluationReport, ScoreBreakdown
from schemas.job_schema import JobDescription, JobRequirement
from services.db_service import DatabaseService


class TestAnalyticsMCP(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_ana_mcp.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        self._orig_get_services = ana_srv.get_services
        self.container = ServiceContainer(db_service=self.db)
        ana_srv.get_services = lambda: self.container

    def tearDown(self):
        ana_srv.get_services = self._orig_get_services
        self.tmp_dir.cleanup()

    def _seed_two_jobs(self):
        jd1 = JobDescription(job_title="Java Developer", mandatory_requirements=[JobRequirement(name="Java", is_mandatory=True)])
        jd2 = JobDescription(job_title="Python Developer", mandatory_requirements=[JobRequirement(name="Python", is_mandatory=True)])

        p1 = CandidateProfile(contact_info=ContactInfo(full_name="Arjun", email="a@test.com", phone="999"), skills=["Java", "Python"])
        r1 = CandidateEvaluationReport(
            candidate_id="c1", source_filename="a.pdf", candidate_name="Arjun", job_title="Java Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=94.0),
        )
        r2 = CandidateEvaluationReport(
            candidate_id="c1", source_filename="a.pdf", candidate_name="Arjun", job_title="Python Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=80.0),
        )
        self.db.save_screening_bundle(
            operation_id="op-ana-1", jd_raw_text="JD1", job_desc=jd1,
            candidate_records=[{"candidate_id": "c1", "content_hash": "h1", "source_filename": "a.pdf", "profile": p1}],
            reports=[r1], total_resumes_processed=1, duplicates_skipped=0, execution_duration_seconds=1.0, errors={}, execution_logs=[],
        )
        self.db.save_screening_bundle(
            operation_id="op-ana-2", jd_raw_text="JD2", job_desc=jd2,
            candidate_records=[{"candidate_id": "c1", "content_hash": "h1", "source_filename": "a.pdf", "profile": p1}],
            reports=[r2], total_resumes_processed=1, duplicates_skipped=0, execution_duration_seconds=1.5, errors={}, execution_logs=[],
        )

    def test_all_six_tools_registered_and_empty_db(self):
        names = [t.name for t in ana_srv.analytics_mcp._tool_manager.list_tools()]
        for expected in [
            "get_recruitment_overview",
            "get_job_analytics",
            "get_screening_analytics",
            "get_candidate_skill_analytics",
            "get_recruitment_activity",
            "compare_job_analytics",
        ]:
            self.assertIn(expected, names)

        ov = ana_srv.get_recruitment_overview()
        self.assertEqual(ov["summary"]["total_jobs"], 0)
        self.assertEqual(ov["summary"]["average_match_score"], 0.0)

    def test_analytics_and_job_comparison_no_pii(self):
        self._seed_two_jobs()
        ov = ana_srv.get_recruitment_overview()
        self.assertEqual(ov["summary"]["total_jobs"], 2)
        self.assertEqual(ov["summary"]["unique_candidates"], 1)
        self.assertEqual(ov["summary"]["total_evaluations"], 2)

        skills = ana_srv.get_candidate_skill_analytics()
        self.assertEqual(skills["total_candidates"], 1)
        self.assertEqual(len(skills["top_skills"]), 2)

        act = ana_srv.get_recruitment_activity()
        self.assertEqual(len(act["recent_candidates"]), 1)
        self.assertNotIn("email", act["recent_candidates"][0])
        self.assertNotIn("phone", act["recent_candidates"][0])

        jobs = self.container.job_service.list_jobs()
        cmp_res = ana_srv.compare_job_analytics([jobs[0]["job_id"], jobs[1]["job_id"]])
        self.assertEqual(len(cmp_res["jobs"]), 2)

        # Invalid inputs rejected
        self.assertIn("error", ana_srv.get_job_analytics("missing_job"))
        self.assertIn("error", ana_srv.compare_job_analytics(["only_one"]))
        self.assertIn("error", ana_srv.get_candidate_skill_analytics(top_n=0))


if __name__ == "__main__":
    unittest.main()

