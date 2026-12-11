"""
Phase 4.5: Knowledge MCP Server Unit Tests.
Uses temporary SQLite databases and mocked ResumeRetriever (no live Ollama).
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from api.dependencies import ServiceContainer
import mcp_servers.knowledge_server as know_srv
from rag.retriever import RetrievedChunk
from schemas.candidate_schema import CandidateProfile, ContactInfo, ExperienceItem
from schemas.evaluation_schema import CandidateEvaluationReport, ScoreBreakdown
from schemas.job_schema import JobDescription, JobRequirement
from services.db_service import DatabaseService


class TestKnowledgeMCP(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_know_mcp.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        jd = JobDescription(
            job_title="Java Developer",
            mandatory_requirements=[JobRequirement(name="Java", is_mandatory=True)],
        )
        p1 = CandidateProfile(
            contact_info=ContactInfo(full_name="Arjun Rao", email="arjun@example.com", phone="+91-90000-10001"),
            skills=["Java", "Spring Boot"],
            experience=[ExperienceItem(title="Java Engineer", company="Acme")],
        )
        r1 = CandidateEvaluationReport(
            candidate_id="cand_arjun",
            source_filename="arjun.pdf",
            candidate_name="Arjun Rao",
            job_title="Java Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=94.0),
        )
        self.db.save_screening_bundle(
            operation_id="op-know-1",
            jd_raw_text="Java Developer JD",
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

        self._orig_get_services = know_srv.get_services
        self._orig_get_retriever = know_srv._get_retriever
        self.container = ServiceContainer(db_service=self.db)
        know_srv.get_services = lambda: self.container

        self.mock_retriever = MagicMock()
        self.mock_retriever.retrieve.return_value = [
            RetrievedChunk(
                chunk_text="3 years Java and Spring Boot",
                candidate_id="cand_arjun",
                source_filename="arjun.pdf",
                page_number=1,
                distance=0.1,
                relevance_score=0.91,
            )
        ]
        know_srv._get_retriever = lambda: self.mock_retriever

    def tearDown(self):
        know_srv.get_services = self._orig_get_services
        know_srv._get_retriever = self._orig_get_retriever
        self.tmp_dir.cleanup()

    def test_all_knowledge_tools_registered(self):
        names = [t.name for t in know_srv.knowledge_mcp._tool_manager.list_tools()]
        for expected in [
            "search_resume_knowledge",
            "retrieve_candidate_evidence",
            "verify_candidate_information",
            "search_knowledge_relationships",
            "retrieve_conversation_context",
        ]:
            self.assertIn(expected, names)

    def test_rag_evidence_and_candidate_isolation(self):
        res = know_srv.retrieve_candidate_evidence("cand_arjun", query="Java")
        self.mock_retriever.retrieve.assert_called_once_with(query="Java", candidate_id="cand_arjun", top_k=3)
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["evidence"][0]["source_file"], "arjun.pdf")
        self.assertEqual(res["evidence"][0]["page_number"], 1)

    def test_verify_candidate_information_authorization(self):
        unauth = know_srv.verify_candidate_information("cand_arjun", "phone")
        self.assertEqual(unauth["status"], "UNAUTHORIZED")

        auth = know_srv.verify_candidate_information("cand_arjun", "phone", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(auth["status"], "VERIFIED")
        self.assertEqual(auth["value"], "+91-90000-10001")

        skills = know_srv.verify_candidate_information("cand_arjun", "skills")
        self.assertEqual(skills["status"], "VERIFIED")
        self.assertIn("Java", skills["value"])

    def test_knowledge_graph_and_mem0_pii_redaction(self):
        rels = know_srv.search_knowledge_relationships("cand_arjun", relation_type="HAS_SKILL")
        self.assertEqual(rels["count"], 2)

        know_srv._memory_adapter.add("hr1", "sess1", "Prefers Java; phone +91-90000-10001 email arjun@example.com")
        ctx = know_srv.retrieve_conversation_context("hr1", "sess1")["context"]
        self.assertEqual(len(ctx), 1)
        self.assertNotIn("90000", ctx[0])
        self.assertNotIn("arjun@example.com", ctx[0])
        self.assertEqual(know_srv.retrieve_conversation_context("hr2", "sess1")["context"], [])


if __name__ == "__main__":
    unittest.main()

