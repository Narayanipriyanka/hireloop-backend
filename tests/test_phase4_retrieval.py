"""
Phase 4: Intelligent Multi-Query Retrieval Tests (25 tests).
Uses isolated temporary SQLite DBs and mocked ChromaDB/KG/MCP adapters.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from agents.recruiter_assistant.entity_resolution_agent import EntityResolutionAgent
from agents.recruiter_assistant.query_understanding_agent import QueryUnderstandingAgent
from agents.recruiter_assistant.retrieval_agent import RetrievalAgent
from schemas.assistant_schema import AssistantIntent, QueryPlan
from services.db_service import DatabaseService
from services.ops import (
    AuthContext,
    CandidateRetrievalService,
    CandidateSearchService,
    JobManagementService,
    RecruitmentAnalyticsService,
)


class TestPhase4Retrieval(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_phase4.db"
        self.db = DatabaseService(db_path=self.db_path)
        self._seed_candidates()
        self.mock_retriever = MagicMock()
        self.mock_retriever.retrieve_for_candidate.return_value = [
            {"text": "Built Spring Boot microservices on AWS.", "source_file": "arjun.pdf", "page_number": 1}
        ]
        self.search_svc = CandidateSearchService(self.db, self.mock_retriever)
        self.retrieval_svc = CandidateRetrievalService(self.db)
        self.job_svc = JobManagementService(self.db)
        self.analytics_svc = RecruitmentAnalyticsService(self.db)
        self.hr_auth = AuthContext(
            user_id="hr-1",
            role="HR_RECRUITER",
            is_authenticated=True,
            email="hr@company.com",
            email_verified=True,
            tenant_id="tenant-a",
        )
        self.agent = RetrievalAgent(
            self.search_svc,
            self.retrieval_svc,
            self.job_svc,
            self.analytics_svc,
            auth_context=self.hr_auth,
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _seed_candidates(self):
        rows = [
            ("cand-arjun", "Arjun Rao", "arjun@example.com", "+91-9000000001", "arjun.pdf"),
            ("cand-meera", "Meera Sharma", "meera@example.com", "+91-9000000002", "meera.pdf"),
            ("cand-charlie", "Charlie Brown", "charlie@example.com", "+91-9000000003", "charlie.pdf"),
            ("cand-priya", "Priya Nair", "priya@example.com", "+91-9000000004", "priya.pdf"),
            ("cand-nophone", "Nikhil Sen", "nikhil@example.com", None, "nikhil.pdf"),
            ("cand-noemail", "Kavya Iyer", None, "+91-9000000006", "kavya.pdf"),
        ]
        with self.db.get_connection() if hasattr(self.db, "get_connection") else self.db.connection() as conn:
            for cid, name, email, phone, fname in rows:
                conn.execute(
                    """
                    INSERT INTO candidates (candidate_id, full_name, email, phone, source_filename, content_hash, profile_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cid, name, email, phone, fname, f"hash-{cid}", "{}", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
                )

    def test_01_single_candidate_phone(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["phone"]))
        self.assertEqual(res["contact"]["phone"], "+91-9000000001")
        self.assertEqual(res["coverage_report"]["found_count"], 1)

    def test_02_two_candidate_phone_retrieval(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun", "cand-meera"], requested_fields=["phone"]))
        self.assertEqual(len(res["candidates_data"]), 2)
        phones = {c["candidate_id"]: c["contact"]["phone"] for c in res["candidates_data"]}
        self.assertEqual(phones["cand-arjun"], "+91-9000000001")
        self.assertEqual(phones["cand-meera"], "+91-9000000002")

    def test_03_four_candidate_phone_retrieval(self):
        cids = ["cand-arjun", "cand-meera", "cand-charlie", "cand-priya"]
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=cids, requested_fields=["phone"]))
        self.assertEqual(len(res["candidates_data"]), 4)
        self.assertEqual(res["coverage_report"]["total_tasks"], 4)
        self.assertEqual(res["coverage_report"]["found_count"], 4)

    def test_04_multiple_fields_for_two_candidates(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun", "cand-meera"], requested_fields=["phone", "email", "projects"]))
        self.assertEqual(res["coverage_report"]["total_tasks"], 6)
        self.assertEqual(res["coverage_report"]["found_count"], 6)

    def test_05_multiple_projects_for_multiple_candidates(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun", "cand-meera"], requested_fields=["projects"], requested_projects=["Spring Boot", "AWS"]))
        self.assertEqual(res["coverage_report"]["found_count"], 2)

    def test_06_candidate_with_no_phone(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-nophone"], requested_fields=["phone"]))
        self.assertEqual(res["coverage_report"]["accounted_for"], 1)
        self.assertEqual(res["coverage_report"]["not_found_count"], 1)
        self.assertEqual(res["coverage_report"]["found_count"], 0)

    def test_07_candidate_with_no_email(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-noemail"], requested_fields=["email"]))
        self.assertEqual(res["coverage_report"]["not_found_count"], 1)

    def test_08_one_missing_while_another_succeeds(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-nophone", "cand-meera"], requested_fields=["phone"]))
        self.assertEqual(res["coverage_report"]["total_tasks"], 2)
        self.assertEqual(res["coverage_report"]["accounted_for"], 2)
        self.assertEqual(res["coverage_report"]["found_count"], 1)
        self.assertEqual(res["coverage_report"]["not_found_count"], 1)

    def test_09_unknown_candidate_id(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-unknown"], requested_fields=["phone"]))
        self.assertEqual(res["coverage_report"]["not_found_count"], 1)

    def test_10_ambiguous_candidate_from_entity_resolution(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_names=["Rahul"], requested_fields=["phone"]))
        self.assertIn("candidates", res)

    def test_11_duplicate_task_prevention(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun", "cand-arjun"], requested_fields=["phone", "phone"]))
        self.assertEqual(res["coverage_report"]["total_tasks"], 1)

    def test_12_candidate_id_preservation(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun", "cand-meera"], requested_fields=["phone"]))
        self.assertEqual([c["candidate_id"] for c in res["candidates_data"]], ["cand-arjun", "cand-meera"])

    def test_13_structured_sqlite_retrieval_source(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["phone"]))
        self.assertEqual(res["retrieval_tasks"][0]["source"], "sqlite")

    def test_14_resume_rag_retrieval_source(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["experience"]))
        self.assertEqual(res["retrieval_tasks"][0]["source"], "chromadb")

    def test_15_project_evidence_retrieval(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["projects"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "retrieved")

    def test_16_skill_evidence_retrieval(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["skills"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "retrieved")

    def test_17_knowledge_graph_retrieval(self):
        kg = MagicMock()
        kg.get_candidate_relationships.return_value = [{"type": "WORKED_ON", "target": "Portal"}]
        self.mock_retriever.retrieve_for_candidate.return_value = []
        agent = RetrievalAgent(self.search_svc, self.retrieval_svc, self.job_svc, self.analytics_svc, auth_context=self.hr_auth, kg_adapter=kg)
        res = agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["projects"]))
        self.assertEqual(res["retrieval_tasks"][0]["source"], "knowledge_graph")
        self.assertEqual(res["retrieval_tasks"][0]["status"], "retrieved")

    def test_18_empty_vector_results(self):
        self.mock_retriever.retrieve_for_candidate.return_value = []
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["projects"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "not_found")

    def test_19_duplicate_vector_chunks_deduplicated(self):
        self.mock_retriever.retrieve_for_candidate.return_value = [
            {"text": "Same chunk"},
            {"text": "Same chunk"},
        ]
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["projects"]))
        self.assertEqual(len(res["candidates_data"][0]["rag_evidence"]), 1)

    def test_20_database_failure_isolated(self):
        bad_svc = MagicMock()
        bad_svc.get_candidate_profile.side_effect = RuntimeError("DB down")
        bad_svc.get_candidate_contact_details.side_effect = RuntimeError("DB down")
        bad_svc.get_candidate_screening_history.return_value = []
        bad_svc.get_candidate_evaluation.return_value = None
        agent = RetrievalAgent(self.search_svc, bad_svc, self.job_svc, self.analytics_svc, auth_context=self.hr_auth)
        res = agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["phone"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "failed")

    def test_21_vector_database_failure_isolated(self):
        self.mock_retriever.retrieve_for_candidate.side_effect = RuntimeError("Chroma down")
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["projects"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "failed")

    def test_22_kg_failure_isolated(self):
        kg = MagicMock()
        kg.get_candidate_relationships.side_effect = RuntimeError("KG error")
        agent = RetrievalAgent(self.search_svc, self.retrieval_svc, self.job_svc, self.analytics_svc, auth_context=self.hr_auth, kg_adapter=kg)
        res = agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["projects"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "failed")

    def test_23_unauthorized_contact_request(self):
        viewer = AuthContext(user_id="v1", role="HR_VIEWER", is_authenticated=True)
        agent = RetrievalAgent(self.search_svc, self.retrieval_svc, self.job_svc, self.analytics_svc, auth_context=viewer)
        res = agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["phone"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "unauthorized")
        self.assertIsNone(res["contact"])

    def test_24_tenant_boundary_enforcement(self):
        mock_ret_svc = MagicMock()
        mock_ret_svc.get_candidate_profile.return_value = {"candidate_id": "cand-arjun", "full_name": "Arjun Rao", "tenant_id": "tenant-b"}
        agent = RetrievalAgent(self.search_svc, mock_ret_svc, self.job_svc, self.analytics_svc, auth_context=self.hr_auth)
        res = agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["cand-arjun"], requested_fields=["phone"]))
        self.assertEqual(res["retrieval_tasks"][0]["status"], "unauthorized")

    def test_25_mandatory_arjun_and_meera_e2e_pipeline(self):
        qa = QueryUnderstandingAgent()
        er = EntityResolutionAgent(self.search_svc, auth_context=self.hr_auth)
        plan = qa.understand("Give Arjun and Meera's phone numbers.")
        er_res = er.resolve(plan)
        plan.candidate_ids = er_res.resolved_candidate_ids
        res = self.agent.retrieve(plan)
        self.assertEqual(res["coverage_report"]["total_tasks"], 2)
        self.assertEqual(res["coverage_report"]["accounted_for"], 2)
        self.assertEqual(res["coverage_report"]["found_count"], 2)


if __name__ == "__main__":
    unittest.main()

