"""
Phase 5: SupervisorAgent.
Manages dependency-aware sequential and parallel read-only task execution,
prevents duplicate execution of completed tasks, and enforces HITL gates.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from agents.planner.task_executor import TaskExecutor
from schemas.planner_schema import (
    PlannedTask,
    RecruitmentExecutionPlan,
    TaskExecutionResult,
)
from services.ops import AuthContext


class SupervisorAgent:
    def __init__(self, executor: Optional[TaskExecutor] = None):
        self.executor = executor or TaskExecutor()

    def execute_plan(
        self,
        plan: RecruitmentExecutionPlan,
        existing_results: Optional[Dict[str, TaskExecutionResult]] = None,
        auth_context: Optional[AuthContext] = None,
        approval_ref: Optional[str] = None,
        approved_operation_id: Optional[str] = None,
    ) -> Dict[str, TaskExecutionResult]:
        results: Dict[str, TaskExecutionResult] = dict(existing_results or {})

        # Group tasks by execution_order
        orders = sorted({t.execution_order for t in plan.tasks})
        for order in orders:
            batch: List[PlannedTask] = [
                t for t in plan.tasks
                if t.execution_order == order and results.get(t.task_id, TaskExecutionResult(task_id=t.task_id, status="PENDING")).status != "COMPLETED"
            ]
            if not batch:
                continue

            # Check dependencies
            ready: List[PlannedTask] = []
            for t in batch:
                deps_ok = all(
                    results.get(dep) is not None and results[dep].status == "COMPLETED"
                    for dep in t.dependencies
                )
                if deps_ok:
                    ready.append(t)
                else:
                    results[t.task_id] = TaskExecutionResult(
                        task_id=t.task_id,
                        status="FAILED",
                        error_code="DEPENDENCY_FAILED",
                        error_message=f"Dependencies not met for {t.task_id}.",
                    )

            if not ready:
                continue

            # Parallelize independent read-only tasks; run side-effect/approval tasks sequentially
            for t in ready:
                if t.tool_name == "create_interview_event" and "proposal_id" not in (t.input_data or {}):
                    prep_res = results.get("t2_prepare_event")
                    if prep_res and isinstance(prep_res.output, dict):
                        proposal_id = (prep_res.output.get("proposal") or {}).get("proposal_id")
                        if proposal_id:
                            t.input_data = {**(t.input_data or {}), "proposal_id": proposal_id}
                elif t.tool_name == "send_custom_candidate_email" and "to_email" not in (t.input_data or {}):
                    draft_res = results.get("t1_draft_email")
                    if draft_res and isinstance(draft_res.output, dict):
                        t.input_data = {
                            **(t.input_data or {}),
                            "to_email": draft_res.output.get("to_email", ""),
                            "subject": draft_res.output.get("subject", ""),
                            "body": draft_res.output.get("body", ""),
                        }
                elif t.tool_name in {"get_candidate_contact", "get_candidate_profile"} and not (t.input_data or {}).get("candidate_id"):
                    resolve_res = results.get("t1_resolve")
                    if resolve_res and isinstance(resolve_res.output, dict):
                        resolved = resolve_res.output.get("resolved") or []
                        cids = [item["candidate_id"] for item in resolved if item.get("candidate_id")]
                        if cids:
                            t.input_data = {**(t.input_data or {}), "candidate_id": cids[0]}
                            if len(cids) > 1:
                                t.input_data["_extra_candidate_ids"] = cids[1:]

            can_parallel = len(ready) > 1 and all(not t.requires_human_approval for t in ready)
            if can_parallel:
                with ThreadPoolExecutor(max_workers=min(len(ready), 4)) as pool:
                    futures = {
                        pool.submit(
                            self.executor.execute,
                            t,
                            plan.operation_id,
                            auth_context,
                            approval_ref,
                            approved_operation_id,
                        ): t.task_id
                        for t in ready
                    }
                    for fut, tid in futures.items():
                        results[tid] = fut.result()
            else:
                for t in ready:
                    res = self.executor.execute(
                        t,
                        plan.operation_id,
                        auth_context,
                        approval_ref,
                        approved_operation_id,
                    )
                    results[t.task_id] = res
                    if res.status in {"PENDING_APPROVAL", "BLOCKED_AUTH"}:
                        return results

        return results

