"""
Dedicated workflow validation tests for Phase 3 Sub-phase 3.3:
Tests RecruiterAssistantWorkflow routing, error handling, metrics, and context.
"""
import unittest
from unittest.mock import MagicMock

from agents.recruiter_assistant import (
    EvidenceVerificationAgent,
    QueryUnderstandingAgent,
    ResponseGenerationAgent,
)
from schemas.assistant_schema import (
    AssistantIntent,
    AssistantResponse,
    ConversationContext,
    QueryPlan,
)
from workflows.recruiter_assistant import RecruiterAssistantWorkflow


class TestRecruiterAssistantWorkflow(unittest.TestCase):
    def _build_workflow(self, retrieval_agent=None, comparison_agent=None, verification_agent=None, response_agent=None, query_agent=None):
        return RecruiterAssistantWorkflow(
            query_agent=query_agent or QueryUnderstandingAgent(),
            retrieval_agent=retrieval_agent or MagicMock(),
            comparison_agent=comparison_agent or MagicMock(),
            verification_agent=verification_agent or EvidenceVerificationAgent(),
            response_agent=response_agent or ResponseGenerationAgent(),
        )

    def test_normal_skill_and_score_search_skips_comparison(self):
        ret = MagicMock()
        ret.retrieve.return_value = {"candidates": [{"candidate_id": "c1", "full_name": "Alice"}]}
        cmp_agent = MagicMock()
        wf = self._build_workflow(retrieval_agent=ret, comparison_agent=cmp_agent)

        resp, ctx = wf.run("Find Python developers above 80%")
        self.assertIsInstance(resp, AssistantResponse)
        self.assertEqual(resp.intent, AssistantIntent.SEARCH_CANDIDATES)
        self.assertEqual(ctx.last_candidate_ids, ["c1"])
        cmp_agent.compare.assert_not_called()
        self.assertEqual(resp.metrics.comparison_ms, 0.0)
        self.assertGreaterEqual(resp.metrics.total_ms, 0.0)

    def test_comparison_routes_through_comparison_node(self):
        ret = MagicMock()
        ret.retrieve.return_value = {"candidate_ids": ["c1", "c2"], "job_id": "j1"}
        cmp_agent = MagicMock()
        cmp_agent.compare.return_value = {
            "job_id": "j1",
            "job_title": "Backend",
            "run_id": "r1",
            "candidates": [
                {"candidate_id": "c1", "candidate_name": "Alice", "overall_match_score": 90.0, "mandatory_score": 100.0, "optional_score": 70.0},
                {"candidate_id": "c2", "candidate_name": "Bob", "overall_match_score": 70.0, "mandatory_score": 70.0, "optional_score": 70.0},
            ],
        }
        wf = self._build_workflow(retrieval_agent=ret, comparison_agent=cmp_agent)
        resp, ctx = wf.run("Compare the first two", ConversationContext(last_candidate_ids=["c1", "c2"], last_job_id="j1"))
        cmp_agent.compare.assert_called_once()
        self.assertEqual(resp.intent, AssistantIntent.COMPARE_CANDIDATES)
        self.assertEqual(ctx.last_job_id, "j1")

    def test_ambiguous_and_empty_queries_skip_retrieval_and_comparison(self):
        ret = MagicMock()
        cmp_agent = MagicMock()
        wf = self._build_workflow(retrieval_agent=ret, comparison_agent=cmp_agent)

        r1, _ = wf.run("   ")
        self.assertTrue(r1.needs_clarification)
        ret.retrieve.assert_not_called()
        cmp_agent.compare.assert_not_called()

        r2, _ = wf.run("Why did this candidate receive 65%?", ConversationContext(last_candidate_ids=["c1", "c2"]))
        self.assertTrue(r2.needs_clarification)
        ret.retrieve.assert_not_called()

    def test_analytics_and_job_queries(self):
        ret = MagicMock()
        ret.retrieve.return_value = {"summary": {"total_jobs": 2, "unique_candidates": 5, "total_screening_runs": 3, "total_evaluations": 6, "average_match_score": 75.0}, "score_distribution": {}}
        wf = self._build_workflow(retrieval_agent=ret)
        resp, _ = wf.run("Show recruitment summary")
        self.assertEqual(resp.intent, AssistantIntent.ANALYTICS)
        self.assertIn("2 jobs", resp.answer_text)

    def test_agent_exceptions_return_controlled_error_response(self):
        ret = MagicMock()
        ret.retrieve.side_effect = RuntimeError("DB offline")
        wf = self._build_workflow(retrieval_agent=ret)
        resp, _ = wf.run("Find Java developers")
        self.assertTrue(resp.needs_clarification)
        self.assertIn("Unable to complete request safely", resp.answer_text)

        ret2 = MagicMock()
        ret2.retrieve.return_value = {"candidates": []}
        ver_err = MagicMock()
        ver_err.verify.side_effect = ValueError("Bad evidence")
        wf2 = self._build_workflow(retrieval_agent=ret2, verification_agent=ver_err)
        resp2, _ = wf2.run("Find Java developers")
        self.assertTrue(resp2.needs_clarification)
        self.assertIn("Verification error", resp2.answer_text)


if __name__ == "__main__":
    unittest.main()

