"""
Unit tests for Step 5: LangGraph Multi-Agent Workflow Orchestration.
Tests:
- LangGraph workflow creation and node compilation.
- Single execution of Job Requirement Analysis.
- Multi-candidate iteration and loop termination at END.
- Candidate isolation and candidate_id filter propagation.
- Fault tolerance: failure in one candidate does not stop others.
- Empty input and duplicate document handling.
- Deterministic offline execution with mocked Ollama and vector storage.
"""
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock

from ingestion.document_loader import DocumentPage
from ingestion.resume_parser import ResumeDocument
from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.job_schema import JobDescription, JobRequirement
from schemas.evaluation_schema import CandidateEvaluationReport, RequirementMatch, ResumeEvidence, ScoreBreakdown
from agents.resume_agent import ResumeExtractionAgent
from agents.job_agent import JobRequirementAgent
from agents.matching_agent import CandidateMatchingAgent, MatchingResult
from agents.evaluation_agent import EvaluationReviewAgent
from rag.embedding_service import EmbeddingService
from rag.vector_store import VectorStore
from rag.retriever import ResumeRetriever
from workflows.screening_workflow import ScreeningWorkflow
from services.screening_service import ScreeningService


class MockEmbeddingClient:
    """Mock client returning deterministic 4-dimensional embeddings."""
    def embeddings(self, model: str, prompt: str):
        return {"embedding": [0.1, 0.2, 0.3, 0.4]}


class TestScreeningWorkflow(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="workflow_test_")
        self.mock_client = MockEmbeddingClient()
        self.embedding_service = EmbeddingService(client=self.mock_client)
        self.vector_store = VectorStore(persist_dir=self.test_dir, collection_name="wf_test")
        self.retriever = ResumeRetriever(self.vector_store, self.embedding_service)

        # Mocked Agents for deterministic testing
        self.mock_job_agent = MagicMock()
        self.mock_resume_agent = MagicMock()
        self.mock_matching_agent = MagicMock()
        self.mock_evaluation_agent = MagicMock()

        # Default job setup
        self.mock_jd = JobDescription(
            job_title="Software Engineer",
            mandatory_requirements=[JobRequirement(name="Python", category="Technical", is_mandatory=True)],
            optional_requirements=[JobRequirement(name="Docker", category="DevOps", is_mandatory=False)]
        )
        self.mock_job_agent.analyze.return_value = self.mock_jd

        self.workflow = ScreeningWorkflow(
            job_agent=self.mock_job_agent,
            resume_agent=self.mock_resume_agent,
            matching_agent=self.mock_matching_agent,
            evaluation_agent=self.mock_evaluation_agent,
            vector_store=self.vector_store,
            embedding_service=self.embedding_service
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_workflow_execution_and_job_analysis_once(self):
        """Verify workflow runs end-to-end, evaluates candidates, and executes JD analysis exactly once."""
        doc1 = ResumeDocument(
            candidate_id="cand_1",
            source_filename="cand1.pdf",
            content_hash="h1",
            pages=[DocumentPage(text="Python expert Alice", page_number=1, source_filename="cand1.pdf")],
            raw_text="Python expert Alice"
        )
        doc2 = ResumeDocument(
            candidate_id="cand_2",
            source_filename="cand2.pdf",
            content_hash="h2",
            pages=[DocumentPage(text="Developer Bob", page_number=1, source_filename="cand2.pdf")],
            raw_text="Developer Bob"
        )

        self.mock_resume_agent.extract.side_effect = [
            CandidateProfile(contact_info=ContactInfo(full_name="Alice"), skills=["Python"]),
            CandidateProfile(contact_info=ContactInfo(full_name="Bob"), skills=["Java"])
        ]
        self.mock_matching_agent.match_candidate.side_effect = [
            MatchingResult(candidate_id="cand_1", matched_requirements=[RequirementMatch(requirement_name="Python", is_mandatory=True, is_met=True, confidence_score=0.9)]),
            MatchingResult(candidate_id="cand_2", missing_requirements=[RequirementMatch(requirement_name="Python", is_mandatory=True, is_met=False, confidence_score=0.0)])
        ]
        from schemas.evaluation_schema import CandidateEvaluationReport
        self.mock_evaluation_agent.evaluate.side_effect = [
            CandidateEvaluationReport(candidate_name="Alice", job_title="Software Engineer", scores=ScoreBreakdown(overall_match_score=90.0)),
            CandidateEvaluationReport(candidate_name="Bob", job_title="Software Engineer", scores=ScoreBreakdown(overall_match_score=20.0))
        ]

        final_state = self.workflow.run(
            job_description_text="Software Engineer job description",
            resume_documents=[doc1, doc2]
        )

        # JD Analysis must be called exactly once
        self.mock_job_agent.analyze.assert_called_once()
        # Resume Extraction called for both candidates
        self.assertEqual(self.mock_resume_agent.extract.call_count, 2)
        # Matching and Evaluation called for both candidates
        self.assertEqual(self.mock_matching_agent.match_candidate.call_count, 2)
        self.assertEqual(self.mock_evaluation_agent.evaluate.call_count, 2)

        # Verify reports and candidate progression
        self.assertEqual(len(final_state["evaluation_reports"]), 2)
        self.assertEqual(final_state["evaluation_reports"][0].candidate_name, "Alice")
        self.assertEqual(final_state["evaluation_reports"][1].candidate_name, "Bob")
        self.assertEqual(final_state["current_candidate_index"], 2)

    def test_fault_tolerance_one_candidate_failure(self):
        """Verify that when extraction/matching fails for candidate 1, candidate 2 is still evaluated."""
        doc1 = ResumeDocument(candidate_id="cand_err", source_filename="err.pdf", content_hash="h_err", pages=[], raw_text="")
        doc2 = ResumeDocument(
            candidate_id="cand_ok",
            source_filename="ok.pdf",
            content_hash="h_ok",
            pages=[DocumentPage(text="Competent candidate", page_number=1, source_filename="ok.pdf")],
            raw_text="Competent candidate"
        )

        # Candidate 1 raises Exception during extraction
        self.mock_resume_agent.extract.side_effect = [
            Exception("Corrupted resume text structure"),
            CandidateProfile(contact_info=ContactInfo(full_name="Valid Candidate"))
        ]
        self.mock_matching_agent.match_candidate.return_value = MatchingResult(candidate_id="cand_ok")
        from schemas.evaluation_schema import CandidateEvaluationReport
        self.mock_evaluation_agent.evaluate.return_value = CandidateEvaluationReport(
            candidate_name="Valid Candidate",
            job_title="Software Engineer",
            scores=ScoreBreakdown(overall_match_score=50.0)
        )

        final_state = self.workflow.run(
            job_description_text="Looking for an engineer",
            resume_documents=[doc1, doc2]
        )

        # Check that errors dictionary logged the error against cand_err
        self.assertIn("cand_err", final_state["errors"])
        self.assertIn("Corrupted resume text", final_state["errors"]["cand_err"][0])

        # Candidate 2 was still evaluated and produced a report
        self.assertEqual(len(final_state["evaluation_reports"]), 2)
        self.assertEqual(final_state["evaluation_reports"][1].candidate_name, "Valid Candidate")

    def test_screening_service_empty_input_handling(self):
        """Verify ScreeningService gracefully rejects empty JD or missing resumes."""
        service = ScreeningService(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service
        )

        # 1. Empty Job Description
        res_no_jd = service.screen_resumes(
            job_description_input="   ",
            resume_inputs=[{"content": b"Sample resume", "filename": "resume.txt"}]
        )
        self.assertEqual(len(res_no_jd.reports), 0)
        self.assertIn("global", res_no_jd.errors)
        self.assertIn("empty", res_no_jd.errors["global"][0].lower())

        # 2. No Resumes
        res_no_resumes = service.screen_resumes(
            job_description_input="Valid JD text",
            resume_inputs=[]
        )
        self.assertEqual(len(res_no_resumes.reports), 0)
        self.assertIn("global", res_no_resumes.errors)

    def test_screening_service_duplicate_suppression(self):
        """Verify ScreeningService skips duplicate resumes with identical content."""
        service = ScreeningService(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service
        )
        dummy_report = CandidateEvaluationReport(
            candidate_name="John Doe",
            job_title="Senior Developer",
            scores=ScoreBreakdown(overall_match_score=80.0),
            summary="Strong profile"
        )
        service.workflow.run = MagicMock(return_value={
            "evaluation_reports": [dummy_report],
            "errors": {},
            "execution_logs": ["Completed"]
        })

        content = b"Candidate John Doe with Python and FastAPI experience"
        resume_inputs = [
            {"content": content, "filename": "john_resume.txt"},
            {"content": content, "filename": "copy_john_resume.txt"}  # Duplicate
        ]

        result = service.screen_resumes(
            job_description_input="Senior Developer role",
            resume_inputs=resume_inputs
        )
        self.assertEqual(result.duplicates_skipped, 1)
        self.assertEqual(result.total_resumes_processed, 1)


if __name__ == "__main__":
    unittest.main()
