"""
Phase 3.5 Automated Tests:
Fast deterministic query understanding, pronoun follow-ups, field-level retrieval,
historical screening intelligence, PII access control, and per-stage timing.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from agents.recruiter_assistant import (
    CandidateComparisonAgent,
    EvidenceVerificationAgent,
    QueryUnderstandingAgent,
    RetrievalAgent,
    ResponseGenerationAgent,
)
from schemas.assistant_schema import AssistantIntent, ConversationContext
from schemas.candidate_schema import CandidateProfile, ContactInfo, ExperienceItem, ProjectItem
from schemas.evaluation_schema import CandidateEvaluationReport, ScoreBreakdown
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
from workflows.recruiter_assistant import RecruiterAssistantWorkflow


class TestPhase35FastAssistant(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_p35.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        jd = JobDescription(
            job_title="Backend Developer",
            mandatory_requirements=[JobRequirement(name="Python", is_mandatory=True)],
        )
        p1 = CandidateProfile(
            contact_info=ContactInfo(full_name="Arjun Rao", email="arjun@example.com", phone="9998887776"),
            skills=["Python", "Django", "PostgreSQL"],
            experience=[ExperienceItem(title="Backend Engineer", company="TechCorp")],
            projects=[ProjectItem(name="RAG Screener", description="Built local AI screener", technologies=["Python", "ChromaDB"])],
        )
        r1 = CandidateEvaluationReport(
            candidate_id="cand_arjun",
            source_filename="arjun.pdf",
            candidate_name="Arjun Rao",
            job_title="Backend Developer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=85.0),
        )
        self.db.save_screening_bundle(
            operation_id="op-p35-1",
            jd_raw_text="Backend Developer JD",
            job_desc=jd,
            candidate_records=[
                {"candidate_id": "cand_arjun", "content_hash": "h_arjun", "source_filename": "arjun.pdf", "profile": p1},
            ],
            reports=[r1],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.2,
            errors={},
            execution_logs=[],
        )

        self.mock_llm = MagicMock()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _build_wf(self, auth_context=None):
        return RecruiterAssistantWorkflow(
            query_agent=QueryUnderstandingAgent(llm_service=self.mock_llm),
            retrieval_agent=RetrievalAgent(
                search_service=CandidateSearchService(self.db),
                retrieval_service=CandidateRetrievalService(self.db),
                job_service=JobManagementService(self.db),
                analytics_service=RecruitmentAnalyticsService(self.db),
                auth_context=auth_context,
            ),
            comparison_agent=CandidateComparisonAgent(CandidateComparisonService(self.db)),
            verification_agent=EvidenceVerificationAgent(),
            response_agent=ResponseGenerationAgent(),
        )

    def test_phone_and_email_only_queries_with_and_without_auth(self):
        # Unauthorized: PII must not be exposed
        wf_unauth = self._build_wf(auth_context=None)
        r_unauth, _ = wf_unauth.run("Give me Arjun's phone number only.")
        self.assertNotIn("9998887776", r_unauth.answer_text)
        self.mock_llm.generate_structured.assert_not_called()

        # Authorized HR: returns strictly the phone number only, no candidate cards
        hr_ctx = AuthContext(user_id="hr1", role="HR_RECRUITER", is_authenticated=True)
        wf_auth = self._build_wf(auth_context=hr_ctx)
        r_phone, ctx = wf_auth.run("Give me Arjun's phone number only.")
        self.assertEqual(r_phone.answer_text, "9998887776")
        self.assertEqual(r_phone.candidate_cards, [])
        self.assertFalse(r_phone.metrics.used_llm)

        # Follow-up pronoun "What projects has he worked on?"
        r_proj, _ = wf_auth.run("What projects has he worked on?", conversation_context=ctx)
        self.assertIn("RAG Screener", r_proj.answer_text)
        self.assertIn("ChromaDB", r_proj.answer_text)
        self.assertNotIn("9998887776", r_proj.answer_text)

    def test_historical_screening_score_without_llm(self):
        wf = self._build_wf()
        r_score, _ = wf.run("What was Arjun's last screening score?")
        self.assertEqual(r_score.intent, AssistantIntent.EXPLAIN_SCORE)
        self.assertIn("85.0%", r_score.answer_text)
        self.assertFalse(r_score.metrics.used_llm)
        self.mock_llm.generate_structured.assert_not_called()

    def test_equivalent_global_screening_history_queries(self):
        wf = self._build_wf()
        phrases = [
            "Show screening history.",
            "Show previous screening history.",
            "Show past screening history.",
            "Display screening history.",
            "Get screening history.",
            "View screening history.",
            "Show me screening history.",
            "What is the screening history?",
            "Show previous screening runs.",
            "Show past screening runs.",
            "List completed screening runs.",
            "What jobs have been screened?",
            "Show completed screening runs.",
            "Give screening details.",
            "Show screening details.",
            "Display screening details.",
            "Get screening details.",
            "Give me screening information.",
            "Show me screening results.",
            "Show latest screening details.",
            "Give me past screening results.",
            "List all screening runs.",
            "What happened in the last screening?",
            "Which candidates were screened?",
        ]
        for q in phrases:
            with self.subTest(query=q):
                resp, _ = wf.run(q)
                self.assertEqual(resp.intent, AssistantIntent.JOB_QUERY)
                self.assertIn("Backend Developer", resp.answer_text)
                self.assertIn("Arjun Rao", resp.answer_text)
                self.assertIn("85.0%", resp.answer_text)
                self.assertNotIn("No matching candidate record was found", resp.answer_text)
                self.assertFalse(resp.metrics.used_llm)

        # Candidate-specific history must NOT route to global JOB_QUERY
        resp_cand, _ = wf.run("Show Arjun's screening history.")
        self.assertEqual(resp_cand.intent, AssistantIntent.SCREENING_HISTORY)
        self.assertIn("Arjun Rao", resp_cand.answer_text)

    def test_lowercase_multi_candidate_and_typo_queries(self):
        hr_ctx = AuthContext(user_id="hr1", role="HR_RECRUITER", is_authenticated=True)
        wf_auth = self._build_wf(auth_context=hr_ctx)

        # Lowercase multi-candidate phone query: QueryUnderstandingAgent extracts both names
        plan = QueryUnderstandingAgent().understand("give arjun rao and meera sharma phone numbers")
        self.assertEqual(plan.intent, AssistantIntent.CANDIDATE_PROFILE)
        self.assertEqual(plan.candidate_names, ["Arjun Rao", "Meera Sharma"])
        self.assertEqual(plan.requested_fields, ["phone"])

        # End-to-end lowercase query on available candidate
        resp, _ = wf_auth.run("give arjun rao phone number")
        self.assertEqual(resp.intent, AssistantIntent.CANDIDATE_PROFILE)
        self.assertIn("Arjun Rao", resp.answer_text)
        self.assertIn("9998887776", resp.answer_text)
        self.assertNotIn("No matching candidate record was found", resp.answer_text)

        # Spelling mistakes in phone/email/skill/compare queries
        r_typo_phone, _ = wf_auth.run("gve arjun rao phne numbr")
        self.assertEqual(r_typo_phone.intent, AssistantIntent.CANDIDATE_PROFILE)
        self.assertIn("9998887776", r_typo_phone.answer_text)

        r_typo_email, _ = wf_auth.run("shw me arjun rao emial")
        self.assertEqual(r_typo_email.intent, AssistantIntent.CANDIDATE_PROFILE)
        self.assertIn("arjun@example.com", r_typo_email.answer_text)

        r_typo_skill, _ = wf_auth.run("fnd pyton devloper")
        self.assertEqual(r_typo_skill.intent, AssistantIntent.SEARCH_CANDIDATES)
        self.assertIn("Found **1** matching candidate(s).", r_typo_skill.answer_text)

        r_typo_cmp, _ = wf_auth.run("compair arjun and meera")
        self.assertEqual(r_typo_cmp.intent, AssistantIntent.COMPARE_CANDIDATES)


if __name__ == "__main__":
    unittest.main()

