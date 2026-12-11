"""
Dedicated unit tests for Phase 3 Sub-phase 3.2:
Tests all 5 Recruiter Assistant agents using unittest and mocks (no live Ollama).
"""
import unittest
from unittest.mock import MagicMock

from agents.recruiter_assistant import (
    CandidateComparisonAgent,
    EvidenceVerificationAgent,
    QueryUnderstandingAgent,
    RetrievalAgent,
    ResponseGenerationAgent,
)
from schemas.assistant_schema import (
    AssistantIntent,
    AssistantResponse,
    Citation,
    ConversationContext,
    ExecutionMetrics,
    QueryPlan,
)
from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    RequirementMatch,
    ResumeEvidence,
    ScoreBreakdown,
)


class TestQueryUnderstandingAgent(unittest.TestCase):
    def setUp(self):
        self.mock_llm = MagicMock()
        self.agent = QueryUnderstandingAgent(llm_service=self.mock_llm)

    def test_skills_min_score_and_top_n_extraction(self):
        p = self.agent.understand("Find top 5 candidates with Python and Django above 80%")
        self.assertEqual(p.intent, AssistantIntent.SEARCH_CANDIDATES)
        self.assertIn("python", p.skills)
        self.assertIn("django", p.skills)
        self.assertEqual(p.min_score, 80.0)
        self.assertEqual(p.top_n, 5)
        self.assertFalse(p.used_llm)

    def test_compare_intent_and_name_extraction(self):
        p = self.agent.understand("Compare Alice Johnson and Bob Smith")
        self.assertEqual(p.intent, AssistantIntent.COMPARE_CANDIDATES)
        self.assertIn("Alice Johnson", p.candidate_names)
        self.assertIn("Bob Smith", p.candidate_names)

    def test_score_explanation_intent(self):
        ctx = ConversationContext(last_candidate_ids=["c1"])
        p = self.agent.understand("Why did this candidate receive 65%?", context=ctx)
        self.assertEqual(p.intent, AssistantIntent.EXPLAIN_SCORE)
        self.assertEqual(p.candidate_ids, ["c1"])
        self.assertEqual(p.min_score, 65.0)

    def test_followup_first_two_and_ambiguous_reference(self):
        ctx_two = ConversationContext(last_candidate_ids=["c1", "c2", "c3"])
        p1 = self.agent.understand("Compare the first two", context=ctx_two)
        self.assertEqual(p1.intent, AssistantIntent.COMPARE_CANDIDATES)
        self.assertEqual(p1.candidate_ids, ["c1", "c2"])

        p2 = self.agent.understand("Why did this candidate receive 65%?", context=ctx_two)
        self.assertTrue(p2.is_ambiguous)
        self.assertEqual(p2.intent, AssistantIntent.CLARIFICATION_NEEDED)

    def test_empty_query_and_llm_fallback(self):
        p_empty = self.agent.understand("   ")
        self.assertTrue(p_empty.is_ambiguous)
        self.assertEqual(p_empty.intent, AssistantIntent.CLARIFICATION_NEEDED)

        self.mock_llm.generate_structured.return_value = QueryPlan(
            intent=AssistantIntent.ANALYTICS,
            raw_question="Give me pipeline health",
        )
        p_llm = self.agent.understand("Give me pipeline health")
        self.assertEqual(p_llm.intent, AssistantIntent.ANALYTICS)
        self.assertTrue(p_llm.used_llm)


class TestRetrievalAgent(unittest.TestCase):
    def setUp(self):
        self.search_svc = MagicMock()
        self.retrieval_svc = MagicMock()
        self.job_svc = MagicMock()
        self.analytics_svc = MagicMock()
        self.agent = RetrievalAgent(
            search_service=self.search_svc,
            retrieval_service=self.retrieval_svc,
            job_service=self.job_svc,
            analytics_service=self.analytics_svc,
        )

    def test_delegates_search_profile_job_and_analytics(self):
        self.search_svc.combined_search.return_value = [{"candidate_id": "c1", "full_name": "Alice"}]
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.SEARCH_CANDIDATES, skills=["python"], min_score=80.0))
        self.search_svc.combined_search.assert_called_once()
        self.assertEqual(len(res["candidates"]), 1)

        self.retrieval_svc.get_candidate_profile.return_value = {"candidate_id": "c1", "full_name": "Alice"}
        self.retrieval_svc.get_candidate_screening_history.return_value = []
        self.retrieval_svc.get_candidate_evaluation.return_value = None
        prof = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=["c1"]))
        self.retrieval_svc.get_candidate_profile.assert_called_once_with("c1")
        self.assertEqual(prof["profile"]["candidate_id"], "c1")

        self.job_svc.list_jobs.return_value = [{"job_id": "j1", "job_title": "Backend"}]
        self.job_svc.get_job_candidates.return_value = []
        jobs = self.agent.retrieve(QueryPlan(intent=AssistantIntent.JOB_QUERY))
        self.job_svc.list_jobs.assert_called_once()
        self.assertEqual(len(jobs["jobs"]), 1)

        self.analytics_svc.get_recruitment_summary.return_value = {"total_jobs": 1}
        self.analytics_svc.get_job_statistics.return_value = []
        self.analytics_svc.get_candidate_score_distribution.return_value = {}
        ana = self.agent.retrieve(QueryPlan(intent=AssistantIntent.ANALYTICS))
        self.analytics_svc.get_recruitment_summary.assert_called_once()
        self.assertEqual(ana["summary"]["total_jobs"], 1)

    def test_missing_candidate_id_returns_empty(self):
        res = self.agent.retrieve(QueryPlan(intent=AssistantIntent.CANDIDATE_PROFILE, candidate_ids=[]))
        self.assertEqual(res["candidates"], [])


class TestCandidateComparisonAgent(unittest.TestCase):
    def test_delegates_and_handles_missing_job(self):
        cmp_svc = MagicMock()
        cmp_svc.compare_candidates_for_job.return_value = {
            "job_id": "j1",
            "job_title": "Backend",
            "run_id": "r1",
            "candidates": [{"candidate_id": "c1", "overall_match_score": 85.0}],
        }
        agent = CandidateComparisonAgent(cmp_svc)
        res = agent.compare(job_id="j1", candidate_ids=["c1"])
        cmp_svc.compare_candidates_for_job.assert_called_once_with(job_id="j1", candidate_ids=["c1"], run_id=None)
        self.assertEqual(res["candidates"][0]["overall_match_score"], 85.0)

        err_res = agent.compare(job_id=None)
        self.assertIn("error", err_res)
        self.assertEqual(err_res["candidates"], [])


class TestEvidenceVerificationAgent(unittest.TestCase):
    def test_extracts_citations_and_preserves_source_and_page(self):
        report = CandidateEvaluationReport(
            candidate_id="c1",
            source_filename="alice.pdf",
            candidate_name="Alice",
            job_title="Backend",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=0.0, overall_match_score=70.0),
            matched_requirements=[
                RequirementMatch(
                    requirement_name="Python",
                    is_mandatory=True,
                    is_met=True,
                    confidence_score=0.9,
                    evidence=[ResumeEvidence(quote="5 yrs Python", source_file="alice.pdf", page_number=2, relevance_score=0.9)],
                )
            ],
        )
        agent = EvidenceVerificationAgent()
        verified, citations = agent.verify({"candidate_id": "c1", "evaluation": report})
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].source_file, "alice.pdf")
        self.assertEqual(citations[0].page_number, 2)
        self.assertEqual(citations[0].quote, "5 yrs Python")


class TestResponseGenerationAgent(unittest.TestCase):
    def setUp(self):
        self.agent = ResponseGenerationAgent()

    def test_search_clarification_analytics_and_empty_responses(self):
        r_search = self.agent.generate(
            QueryPlan(intent=AssistantIntent.SEARCH_CANDIDATES),
            {"candidates": [{"candidate_id": "c1", "full_name": "Alice"}]},
            [],
            metrics=ExecutionMetrics(total_ms=12.5),
        )
        self.assertIsInstance(r_search, AssistantResponse)
        self.assertEqual(r_search.referenced_candidate_ids, ["c1"])
        self.assertNotIn("email", r_search.answer_text.lower())

        r_clarify = self.agent.generate(
            QueryPlan(intent=AssistantIntent.CLARIFICATION_NEEDED, is_ambiguous=True, clarification_prompt="Which candidate?"),
            {},
            [],
        )
        self.assertTrue(r_clarify.needs_clarification)

        r_empty = self.agent.generate(
            QueryPlan(intent=AssistantIntent.SEARCH_CANDIDATES),
            {"candidates": []},
            [],
        )
        self.assertIn("No candidates matched", r_empty.answer_text)


if __name__ == "__main__":
    unittest.main()

