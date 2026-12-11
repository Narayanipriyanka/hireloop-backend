"""
Phase 4.4: Screening MCP Server Unit Tests.
Uses temporary SQLite databases and mocked ScreeningService (no live Ollama).
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from api.dependencies import ServiceContainer
import mcp_servers.screening_server as scr_srv
from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    RequirementMatch,
    ResumeEvidence,
    ScoreBreakdown,
)
from schemas.job_schema import JobDescription, JobRequirement
from services.db_service import DatabaseService
from services.screening_service import ScreeningServiceResult


class TestScreeningMCP(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_scr_mcp.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        jd = JobDescription(
            job_title="Junior Java Developer",
            mandatory_requirements=[JobRequirement(name="Java", is_mandatory=True)],
            optional_requirements=[JobRequirement(name="Docker", is_mandatory=False)],
        )
        p1 = CandidateProfile(
            contact_info=ContactInfo(full_name="Arjun Rao"),
            skills=["Java", "Spring Boot"],
        )
        r1 = CandidateEvaluationReport(
            candidate_id="cand_arjun",
            source_filename="arjun.pdf",
            candidate_name="Arjun Rao",
            job_title="Junior Java Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=80.0, overall_match_score=94.0),
            matched_requirements=[
                RequirementMatch(
                    requirement_name="Java",
                    is_mandatory=True,
                    is_met=True,
                    confidence_score=0.95,
                    evidence=[ResumeEvidence(quote="3 yrs Java", source_file="arjun.pdf", page_number=1, relevance_score=0.9)],
                )
            ],
            missing_requirements=["Docker"],
        )
        self.run_id = self.db.save_screening_bundle(
            operation_id="op-scr-mcp-1",
            jd_raw_text="Junior Java Developer JD",
            job_desc=jd,
            candidate_records=[
                {"candidate_id": "cand_arjun", "content_hash": "h1", "source_filename": "arjun.pdf", "profile": p1},
            ],
            reports=[r1],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.0,
            errors={},
            execution_logs=[],
        )
        self.job_id = self.db.list_screening_runs()[0]["job_id"]

        self._orig_get_services = scr_srv.get_services
        self._orig_get_screening = scr_srv._get_screening_service
        self.container = ServiceContainer(db_service=self.db)
        scr_srv.get_services = lambda: self.container

        self.mock_screening = MagicMock()
        self.mock_screening.job_agent.analyze.return_value = jd
        self.mock_screening.screen_resumes.return_value = ScreeningServiceResult(
            reports=[r1],
            total_resumes_processed=1,
            duplicates_skipped=0,
            run_id=self.run_id,
            operation_id="op-scr-mcp-1",
        )
        scr_srv._get_screening_service = lambda: self.mock_screening

    def tearDown(self):
        scr_srv.get_services = self._orig_get_services
        scr_srv._get_screening_service = self._orig_get_screening
        self.tmp_dir.cleanup()

    def test_all_screening_tools_registered(self):
        names = [t.name for t in scr_srv.screening_mcp._tool_manager.list_tools()]
        for expected in [
            "analyze_job_description",
            "screen_candidates",
            "get_candidate_screening_result",
            "compare_candidate_screening_results",
            "get_job_screening_summary",
            "explain_candidate_score",
        ]:
            self.assertIn(expected, names)

    def test_analyze_jd_and_screen_candidates_auth(self):
        jd_res = scr_srv.analyze_job_description("Junior Java Developer")
        self.assertEqual(jd_res["job_description"]["job_title"], "Junior Java Developer")

        # Unauthorized screening rejected
        unauth = scr_srv.screen_candidates("JD", [{"filename": "a.pdf", "content": b"x"}], user_id=None, user_role=None)
        self.assertFalse(unauth["authorized"])
        self.mock_screening.screen_resumes.assert_not_called()

        # Authorized screening delegates to ScreeningService
        auth = scr_srv.screen_candidates(
            "JD",
            [{"filename": "a.pdf", "content": b"x"}],
            operation_id="op-123",
            user_id="hr1",
            user_role="HR_RECRUITER",
        )
        self.assertTrue(auth["authorized"])
        self.assertEqual(auth["run_id"], self.run_id)
        self.mock_screening.screen_resumes.assert_called_once()

    def test_get_result_compare_summary_and_explain_score(self):
        res = scr_srv.get_candidate_screening_result("cand_arjun", run_id=self.run_id)
        self.assertEqual(res["result"]["scores"]["overall_match_score"], 94.0)

        comp = scr_srv.compare_candidate_screening_results(job_id=self.job_id, run_id=self.run_id)
        self.assertEqual(len(comp["candidates"]), 1)

        summary = scr_srv.get_job_screening_summary(job_id=self.job_id)
        self.assertEqual(summary["total_evaluations"], 1)

        exp = scr_srv.explain_candidate_score("cand_arjun", run_id=self.run_id)
        self.assertIn("70% Mandatory + 30% Optional", exp["formula"])
        self.assertEqual(exp["scores"]["overall_match_score"], 94.0)
        self.assertEqual(exp["missing_requirements"], ["Docker"])

        # Invalid IDs rejected cleanly
        self.assertIn("error", scr_srv.get_candidate_screening_result("missing_cand"))
        self.assertIn("error", scr_srv.get_job_screening_summary("missing_job"))


if __name__ == "__main__":
    unittest.main()

