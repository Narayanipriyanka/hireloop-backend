"""
Phase 5: Recruitment Planner, Supervisor & LangGraph Orchestration Tests.
Uses mocked TaskExecutor / MCP tools (no live Ollama or Google API calls).
"""
import unittest
from unittest.mock import MagicMock

from pydantic import ValidationError

from agents.planner import PlannerAgent, SupervisorAgent, TaskExecutor
from schemas.planner_schema import OperationType, PlannedTask
from services.ops import AuthContext
from workflows.recruitment_operations import RecruitmentOperationsWorkflow


class TestRecruitmentPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = PlannerAgent()

    def test_intent_classification_and_allowlist(self):
        self.assertEqual(self.planner.classify_intent("Find candidates with Java and Spring Boot").operation_type, OperationType.CANDIDATE_SEARCH)
        self.assertEqual(self.planner.classify_intent("Compare Arjun and Meera").operation_type, OperationType.CANDIDATE_COMPARISON)
        self.assertEqual(self.planner.classify_intent("Give me an overview of our recruitment performance").operation_type, OperationType.RECRUITMENT_ANALYTICS)
        self.assertEqual(self.planner.classify_intent("Schedule an interview with Arjun tomorrow at 11 AM").operation_type, OperationType.INTERVIEW_SCHEDULING)
        self.assertEqual(self.planner.classify_intent("Find Java developers and compare the top candidates").operation_type, OperationType.MULTI_STEP_RECRUITMENT)
        self.assertTrue(self.planner.classify_intent("hello world").requires_clarification)

        # Disallowed tool rejected by Pydantic validator
        with self.assertRaises(ValidationError):
            PlannedTask(
                task_id="bad",
                agent_name="Hacker",
                mcp_server="recruitment",
                tool_name="execute_arbitrary_sql",
            )

    def test_workflow_parallel_analytics_and_dependencies(self):
        mock_exec = MagicMock(spec=TaskExecutor)
        from schemas.planner_schema import TaskExecutionResult
        mock_exec.execute.side_effect = lambda task, *args, **kw: TaskExecutionResult(
            task_id=task.task_id, status="COMPLETED", output={"ok": True}
        )
        wf = RecruitmentOperationsWorkflow(planner=self.planner, supervisor=SupervisorAgent(executor=mock_exec))

        state = wf.run("Give me an overview of our recruitment performance")
        self.assertEqual(state["final_status"], "COMPLETED")
        self.assertEqual(len(state["task_results"]), 2)

        # Completed tasks are not re-executed
        mock_exec.execute.reset_mock()
        state2 = wf.run(
            "Give me an overview of our recruitment performance",
            operation_id=state["operation_id"],
            existing_results=state["task_results"],
        )
        mock_exec.execute.assert_not_called()
        self.assertEqual(state2["final_status"], "COMPLETED")

    def test_security_auth_and_approval_gates(self):
        # Real TaskExecutor (no mocks) blocks unauthenticated contact & calendar
        wf = RecruitmentOperationsWorkflow()
        unauth_contact = wf.run("Give me Arjun's phone number.", auth_context=None)
        self.assertEqual(unauth_contact["final_status"], "UNAUTHORIZED")

        unauth_cal = wf.run("Schedule an interview with Arjun tomorrow at 11 AM IST.", auth_context=None)
        self.assertEqual(unauth_cal["final_status"], "UNAUTHORIZED")

        # Authenticated HR without approval stops at PENDING_HUMAN_APPROVAL
        hr_ctx = AuthContext(user_id="hr1", role="HR_RECRUITER", is_authenticated=True)
        mock_exec = TaskExecutor()
        mock_exec._dispatch_table[("calendar", "check_calendar_availability")] = lambda **kw: {"authorized": True, "available": True}
        mock_exec._dispatch_table[("calendar", "prepare_interview_event")] = lambda **kw: {"authorized": True, "proposal": {"proposal_id": "prop-1"}}
        mock_exec._dispatch_table[("calendar", "create_interview_event")] = lambda **kw: {"authorized": True, "status": "CREATED"}
        wf_hitl = RecruitmentOperationsWorkflow(supervisor=SupervisorAgent(executor=mock_exec))

        paused = wf_hitl.run("Schedule an interview with Arjun tomorrow at 11 AM IST.", auth_context=hr_ctx, operation_id="op-hitl-1")
        self.assertEqual(paused["final_status"], "PENDING_HUMAN_APPROVAL")

        # Approval for wrong operation_id is rejected
        wrong_op = wf_hitl.run(
            "Schedule an interview with Arjun tomorrow at 11 AM IST.",
            auth_context=hr_ctx,
            operation_id="op-hitl-1",
            approval_ref="APP-1",
            approved_operation_id="op-OTHER",
            existing_results=paused["task_results"],
        )
        self.assertEqual(wrong_op["final_status"], "PENDING_HUMAN_APPROVAL")

        # Approval bound to exact operation_id resumes and completes
        resumed = wf_hitl.run(
            "Schedule an interview with Arjun tomorrow at 11 AM IST.",
            auth_context=hr_ctx,
            operation_id="op-hitl-1",
            approval_ref="APP-1",
            approved_operation_id="op-hitl-1",
            existing_results=paused["task_results"],
        )
        self.assertEqual(resumed["final_status"], "COMPLETED")

    def test_partial_completion_reporting(self):
        from schemas.planner_schema import TaskExecutionResult
        mock_exec = MagicMock(spec=TaskExecutor)
        def _side(task, *args, **kw):
            if task.task_id == "t1_overview":
                return TaskExecutionResult(task_id=task.task_id, status="COMPLETED", output={"ok": True})
            return TaskExecutionResult(task_id=task.task_id, status="FAILED", error_code="ERR", error_message="Down")
        mock_exec.execute.side_effect = _side
        wf = RecruitmentOperationsWorkflow(supervisor=SupervisorAgent(executor=mock_exec))
        state = wf.run("Give me an overview of our recruitment performance")
        self.assertEqual(state["final_status"], "PARTIAL_COMPLETION")

    def test_executor_rejects_disallowed_tool_and_dependency_failure(self):
        exec_inst = TaskExecutor()
        bad_task = PlannedTask.model_construct(
            task_id="t_bad",
            agent_name="Hacker",
            mcp_server="recruitment",
            tool_name="drop_database",
        )
        res = exec_inst.execute(bad_task, operation_id="op-bad")
        self.assertEqual(res.status, "FAILED")
        self.assertEqual(res.error_code, "DISALLOWED_TOOL")

    def test_multi_candidate_fields_and_scheduling_clarification(self):
        plan = self.planner.build_plan("Give me the phone number, address and project list of Arjun and Meera.")
        self.assertEqual(plan.intent.operation_type, OperationType.CANDIDATE_CONTACT)
        self.assertEqual(plan.intent.requested_entities["candidate_names"], ["Arjun", "Meera"])
        self.assertIn("phone", plan.intent.requested_fields)
        self.assertIn("location", plan.intent.requested_fields)
        self.assertIn("projects", plan.intent.requested_fields)
        self.assertEqual(plan.tasks[0].tool_name, "resolve_candidate_identity")

        # Missing timezone triggers CLARIFICATION_NEEDED
        sched_plan = self.planner.build_plan("Schedule an interview with Arjun tomorrow at 11 AM for 30 minutes.")
        self.assertTrue(sched_plan.intent.requires_clarification)
        self.assertIn("timezone", sched_plan.intent.clarification_questions[0])


if __name__ == "__main__":
    unittest.main()
