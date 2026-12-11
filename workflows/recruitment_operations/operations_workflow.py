"""
Phase 5: Centralized LangGraph StateGraph for AI Recruitment Operations.
Coordinates PlannerAgent, SupervisorAgent, and existing MCP servers with
conditional routing, HITL approval gates, and partial-completion reporting.
"""
from typing import Any, Dict, Optional
import uuid

import utils.compat  # noqa: F401
from langgraph.graph import END, START, StateGraph

from agents.planner import PlannerAgent, SupervisorAgent
from schemas.planner_schema import TaskExecutionResult
from services.ops import AuthContext
from workflows.recruitment_operations.operations_state import OperationsState


class RecruitmentOperationsWorkflow:
    def __init__(
        self,
        planner: Optional[PlannerAgent] = None,
        supervisor: Optional[SupervisorAgent] = None,
    ):
        self.planner = planner or PlannerAgent()
        self.supervisor = supervisor or SupervisorAgent()
        self.app = self._build_graph()

    def _node_plan(self, state: OperationsState) -> Dict[str, Any]:
        plan = self.planner.build_plan(
            question=state["user_question"],
            operation_id=state["operation_id"],
        )
        return {"plan": plan}

    def _node_execute(self, state: OperationsState) -> Dict[str, Any]:
        plan = state["plan"]
        results = self.supervisor.execute_plan(
            plan=plan,
            existing_results=state.get("task_results"),
            auth_context=state.get("auth_context"),
            approval_ref=state.get("approval_ref"),
            approved_operation_id=state.get("approved_operation_id"),
        )
        return {"task_results": results}

    def _node_finalize(self, state: OperationsState) -> Dict[str, Any]:
        plan = state["plan"]
        results = state.get("task_results", {})

        if plan.intent.requires_clarification:
            return {
                "final_status": "CLARIFICATION_NEEDED",
                "final_answer": " ".join(plan.intent.clarification_questions),
            }

        statuses = [r.status for r in results.values()]
        action_desc = (plan.intent.description or "the requested operation").rstrip(".")
        failed_reasons = [
            r.error_message
            for r in results.values()
            if r.status == "FAILED" and r.error_message and r.error_code != "DEPENDENCY_FAILED"
        ] or [
            r.error_message
            for r in results.values()
            if r.status == "FAILED" and r.error_message
        ]

        if "PENDING_APPROVAL" in statuses:
            return {
                "final_status": "PENDING_HUMAN_APPROVAL",
                "final_answer": f"Approval required to proceed: {action_desc}. Please approve to continue.",
            }
        if "BLOCKED_AUTH" in statuses:
            return {
                "final_status": "UNAUTHORIZED",
                "final_answer": "Unauthorized: Authenticated HR role is required for this operation.",
            }
        if any(s == "FAILED" for s in statuses) and any(s == "COMPLETED" for s in statuses):
            reason = f" Reason: {failed_reasons[0]}" if failed_reasons else ""
            return {
                "final_status": "PARTIAL_COMPLETION",
                "final_answer": f"Partially completed: {action_desc}.{reason}",
            }
        if any(s == "FAILED" for s in statuses):
            reason = failed_reasons[0] if failed_reasons else "Unknown error."
            return {
                "final_status": "FAILED",
                "final_answer": f"Operation failed: {reason}",
            }
        contact_res = results.get("t2_contact") or results.get("t1_contact")
        if contact_res and contact_res.status == "COMPLETED" and isinstance(contact_res.output, dict):
            raw_items = contact_res.output.get("_multi") if isinstance(contact_res.output.get("_multi"), list) else [contact_res.output]
            req_fields = [f.lower() for f in (plan.intent.requested_fields or [])]

            def _fmt_val(val: Any) -> str:
                if isinstance(val, list):
                    return "; ".join(_fmt_val(v) for v in val) if val else "None listed"
                if isinstance(val, dict):
                    return ", ".join(str(v) for v in val.values() if v)
                return str(val)

            lines = []
            for raw_out in raw_items:
                if not isinstance(raw_out, dict):
                    continue
                out = (
                    raw_out.get("contact")
                    if isinstance(raw_out.get("contact"), dict)
                    else raw_out.get("profile")
                    if isinstance(raw_out.get("profile"), dict)
                    else raw_out
                )
                name = out.get("full_name") or out.get("name") or raw_out.get("full_name") or "Candidate"
                parts = []
                if not req_fields or "phone" in req_fields:
                    if out.get("phone"):
                        parts.append(f"Phone: {out['phone']}")
                if not req_fields or "email" in req_fields:
                    if out.get("email"):
                        parts.append(f"Email: {out['email']}")
                for field in req_fields:
                    if field not in ("phone", "email") and out.get(field) is not None:
                        parts.append(f"{field.capitalize()}: {_fmt_val(out[field])}")
                if parts:
                    summary_str = ", ".join(parts)
                elif req_fields and not any(f in ("phone", "email") for f in req_fields):
                    summary_str = f"{', '.join(f.capitalize() for f in req_fields)}: Not found in resume"
                else:
                    summary_str = f"Phone: {out.get('phone', 'N/A')}, Email: {out.get('email', 'N/A')}"
                lines.append(f"{name} — {summary_str}")

            return {
                "final_status": "COMPLETED",
                "final_answer": "\n".join(lines) if lines else f"Completed: {action_desc}.",
            }

        return {
            "final_status": "COMPLETED",
            "final_answer": f"Completed: {action_desc}.",
        }

    @staticmethod
    def _route_after_plan(state: OperationsState) -> str:
        plan = state.get("plan")
        if plan is None or plan.intent.requires_clarification or not plan.tasks:
            return "finalize"
        return "execute"

    def _build_graph(self):
        builder = StateGraph(OperationsState)
        builder.add_node("plan", self._node_plan)
        builder.add_node("execute", self._node_execute)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "plan")
        builder.add_conditional_edges(
            "plan",
            self._route_after_plan,
            {"execute": "execute", "finalize": "finalize"},
        )
        builder.add_edge("execute", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile()

    def run(
        self,
        user_question: str,
        auth_context: Optional[AuthContext] = None,
        operation_id: Optional[str] = None,
        approval_ref: Optional[str] = None,
        approved_operation_id: Optional[str] = None,
        existing_results: Optional[Dict[str, TaskExecutionResult]] = None,
    ) -> OperationsState:
        initial: OperationsState = {
            "user_question": user_question,
            "operation_id": operation_id or str(uuid.uuid4()),
            "auth_context": auth_context,
            "approval_ref": approval_ref,
            "approved_operation_id": approved_operation_id,
            "plan": None,
            "task_results": dict(existing_results or {}),
            "final_status": "INITIALIZED",
            "final_answer": "",
            "errors": [],
        }
        return self.app.invoke(initial)

