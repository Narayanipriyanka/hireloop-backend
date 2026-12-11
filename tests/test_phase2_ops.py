"""
Unit and integration tests for Phase 2: Recruitment Operations Services.
Uses temporary SQLite databases and mocked ResumeRetriever (no live Ollama).
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from rag.retriever import RetrievedChunk
from schemas.candidate_schema import CandidateProfile, ContactInfo, ExperienceItem
from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    RequirementMatch,
    ResumeEvidence,
    ScoreBreakdown,
)
from schemas.job_schema import JobDescription, JobRequirement
from services.db_service import DatabaseService
from services.ops import (
    AuthContext,
    CandidateComparisonService,
    CandidateRetrievalService,
    CandidateSearchService,
    JobManagementService,
    RecruitmentAnalyticsService,
)


class TestPhase2RecruitmentOps(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_phase2.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        self.mock_retriever = MagicMock()
        self.search_svc = CandidateSearchService(self.db, retriever=self.mock_retriever)
        self.retrieval_svc = CandidateRetrievalService(self.db)
        self.comparison_svc = CandidateComparisonService(self.db)
        self.job_svc = JobManagementService(self.db)
        self.analytics_svc = RecruitmentAnalyticsService(self.db)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _seed_two_jobs_and_candidates(self):
        jd1 = JobDescription(
            job_title="Java Backend Engineer",
            mandatory_requirements=[JobRequirement(name="Java", is_mandatory=True)],
            optional_requirements=[JobRequirement(name="Spring Boot", is_mandatory=False)],
        )
        jd2 = JobDescription(
            job_title="React Frontend Engineer",
            mandatory_requirements=[JobRequirement(name="React", is_mandatory=True)],
        )

        p1 = CandidateProfile(
            contact_info=ContactInfo(full_name="Alice Rao", email="alice@example.com", phone="123456"),
            skills=["Java", "Spring Boot", "PostgreSQL"],
            experience=[ExperienceItem(title="Senior Java Developer", company="Acme", responsibilities=["Built REST APIs"])],
        )
        p2 = CandidateProfile(
            contact_info=ContactInfo(full_name="Bob Nair", email="bob@example.com"),
            skills=["React", "Node.js"],
            experience=[ExperienceItem(title="Frontend Engineer", company="Beta")],
        )

        r1 = CandidateEvaluationReport(
            candidate_id="cand_alice",
            source_filename="alice_java.pdf",
            candidate_name="Alice Rao",
            job_title="Java Backend Engineer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=100.0, overall_match_score=100.0),
            matched_requirements=[
                RequirementMatch(
                    requirement_name="Java",
                    is_mandatory=True,
                    is_met=True,
                    confidence_score=0.95,
                    evidence=[ResumeEvidence(quote="5 yrs Java", source_file="alice_java.pdf", page_number=1, relevance_score=0.9)],
                )
            ],
            strengths=["Strong Java & Spring Boot"],
        )
        r2 = CandidateEvaluationReport(
            candidate_id="cand_bob",
            source_filename="bob_react.pdf",
            candidate_name="Bob Nair",
            job_title="Java Backend Engineer",
            scores=ScoreBreakdown(mandatory_score=0.0, optional_score=0.0, overall_match_score=0.0),
            missing_requirements=["Java"],
        )

        self.run1_id = self.db.save_screening_bundle(
            operation_id="op-java-1",
            jd_raw_text="Java Backend JD",
            job_desc=jd1,
            candidate_records=[
                {"candidate_id": "cand_alice", "content_hash": "h_alice", "source_filename": "alice_java.pdf", "profile": p1},
                {"candidate_id": "cand_bob", "content_hash": "h_bob", "source_filename": "bob_react.pdf", "profile": p2},
            ],
            reports=[r1, r2],
            total_resumes_processed=2,
            duplicates_skipped=0,
            execution_duration_seconds=1.5,
            errors={},
            execution_logs=[],
        )

        # Second job evaluating Alice again
        r1_job2 = CandidateEvaluationReport(
            candidate_id="cand_alice",
            source_filename="alice_java.pdf",
            candidate_name="Alice Rao",
            job_title="React Frontend Engineer",
            scores=ScoreBreakdown(mandatory_score=0.0, optional_score=0.0, overall_match_score=0.0),
            missing_requirements=["React"],
        )
        self.run2_id = self.db.save_screening_bundle(
            operation_id="op-react-1",
            jd_raw_text="React Frontend JD",
            job_desc=jd2,
            candidate_records=[
                {"candidate_id": "cand_alice", "content_hash": "h_alice", "source_filename": "alice_java.pdf", "profile": p1},
            ],
            reports=[r1_job2],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.0,
            errors={},
            execution_logs=[],
        )

    def test_empty_database_behavior(self):
        self.assertEqual(self.search_svc.search_by_name("Alice"), [])
        self.assertEqual(self.job_svc.list_jobs(), [])
        summary = self.analytics_svc.get_recruitment_summary()
        self.assertEqual(summary["unique_candidates"], 0)
        self.assertEqual(summary["average_match_score"], 0.0)
        self.assertEqual(self.analytics_svc.get_candidate_score_distribution()["80-100"], 0)

    def test_search_filters_and_sql_injection_resistance(self):
        self._seed_two_jobs_and_candidates()
        self.assertEqual(len(self.search_svc.search_by_name("Alice")), 1)
        self.assertEqual(len(self.search_svc.search_by_skills(["Java", "Spring Boot"])), 1)
        self.assertEqual(len(self.search_svc.search_by_experience("REST APIs")), 1)
        self.assertEqual(len(self.search_svc.search_by_score(80.0)), 1)

        combined = self.search_svc.combined_search(name="Alice", skills=["PostgreSQL"], min_score=80.0)
        self.assertEqual(len(combined), 1)
        self.assertEqual(combined[0]["candidate_id"], "cand_alice")

        # SQL injection attempt must be safely parameterized
        self.assertEqual(self.search_svc.search_by_name("'; DROP TABLE candidates; --"), [])
        self.assertEqual(self.analytics_svc.get_recruitment_summary()["unique_candidates"], 2)

    def test_semantic_search_skips_stale_chromadb_records(self):
        self._seed_two_jobs_and_candidates()
        self.mock_retriever.retrieve.return_value = [
            RetrievedChunk(chunk_text="Java Spring", candidate_id="cand_alice", source_filename="alice_java.pdf", page_number=1, distance=0.1, relevance_score=0.9),
            RetrievedChunk(chunk_text="Stale chunk", candidate_id="stale_cand_999", source_filename="old.pdf", page_number=1, distance=0.2, relevance_score=0.8),
        ]
        res = self.search_svc.semantic_search("Java")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["candidate_id"], "cand_alice")

    def test_candidate_retrieval_pii_authorization_and_history(self):
        self._seed_two_jobs_and_candidates()
        profile = self.retrieval_svc.get_candidate_profile("cand_alice")
        self.assertNotIn("email", profile)
        self.assertEqual(len(self.retrieval_svc.get_candidate_screening_history("cand_alice")), 2)

        with self.assertRaises(PermissionError):
            self.retrieval_svc.get_candidate_contact_details("cand_alice", auth_context=None)
        with self.assertRaises(PermissionError):
            self.retrieval_svc.get_candidate_contact_details(
                "cand_alice",
                auth_context=AuthContext(user_id="u1", role="GUEST", is_authenticated=True),
            )

        hr_ctx = AuthContext(user_id="hr1", role="HR_ADMIN", is_authenticated=True)
        contact = self.retrieval_svc.get_candidate_contact_details("cand_alice", auth_context=hr_ctx)
        self.assertEqual(contact["email"], "alice@example.com")

    def test_candidate_comparison_and_job_management(self):
        self._seed_two_jobs_and_candidates()
        jobs = self.job_svc.list_jobs()
        self.assertEqual(len(jobs), 2)
        java_job = next(j for j in jobs if j["job_title"] == "Java Backend Engineer")

        comp = self.comparison_svc.compare_candidates_for_job(job_id=java_job["job_id"], run_id=self.run1_id)
        self.assertEqual(len(comp["candidates"]), 2)
        self.assertEqual(comp["candidates"][0]["candidate_id"], "cand_alice")
        self.assertEqual(comp["candidates"][1]["projects"], ["Unavailable"])

        with self.assertRaises(ValueError):
            self.comparison_svc.compare_candidates_for_job(job_id="invalid_job_id")

    def test_analytics_distinct_counts(self):
        self._seed_two_jobs_and_candidates()
        summary = self.analytics_svc.get_recruitment_summary()
        self.assertEqual(summary["total_jobs"], 2)
        self.assertEqual(summary["unique_candidates"], 2)
        self.assertEqual(summary["total_screening_runs"], 2)
        self.assertEqual(summary["total_evaluations"], 3)
        self.assertEqual(summary["high_match_candidates"], 1)


if __name__ == "__main__":
    unittest.main()

