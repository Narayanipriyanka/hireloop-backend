"""
Phase 5: TaskExecutor.
Dispatches allowlisted MCP tools to the existing MCP servers,
enforces AuthContext and approval_ref binding, and records TaskExecutionResult.
"""
from datetime import datetime, timezone
import time
from typing import Any, Callable, Dict, Optional

import mcp_servers.analytics_server as ana_srv
import mcp_servers.calendar_server as cal_srv
import mcp_servers.email_server as email_srv
import mcp_servers.knowledge_server as know_srv
import mcp_servers.recruitment_server as rec_srv
import mcp_servers.screening_server as scr_srv
from schemas.planner_schema import ALLOWED_MCP_TOOLS, PlannedTask, TaskExecutionResult
from services.ops import AuthContext


class TaskExecutor:
    def __init__(self):
        self._dispatch_table: Dict[tuple, Callable[..., Dict[str, Any]]] = {
            ("recruitment", "search_candidates"): rec_srv.search_candidates,
            ("recruitment", "get_candidate_profile"): rec_srv.get_candidate_profile,
            ("recruitment", "get_candidate_contact"): rec_srv.get_candidate_contact,
            ("recruitment", "list_jobs"): rec_srv.list_jobs,
            ("recruitment", "get_screening_history"): rec_srv.get_screening_history,
            ("recruitment", "resolve_candidate_identity"): rec_srv.resolve_candidate_identity,
            ("screening", "analyze_job_description"): scr_srv.analyze_job_description,
            ("screening", "get_candidate_screening_result"): scr_srv.get_candidate_screening_result,
            ("screening", "compare_candidate_screening_results"): scr_srv.compare_candidate_screening_results,
            ("screening", "get_job_screening_summary"): scr_srv.get_job_screening_summary,
            ("screening", "explain_candidate_score"): scr_srv.explain_candidate_score,
            ("knowledge", "search_resume_knowledge"): know_srv.search_resume_knowledge,
            ("knowledge", "retrieve_candidate_evidence"): know_srv.retrieve_candidate_evidence,
            ("knowledge", "verify_candidate_information"): know_srv.verify_candidate_information,
            ("knowledge", "search_knowledge_relationships"): know_srv.search_knowledge_relationships,
            ("analytics", "get_recruitment_overview"): ana_srv.get_recruitment_overview,
            ("analytics", "get_job_analytics"): ana_srv.get_job_analytics,
            ("analytics", "get_screening_analytics"): ana_srv.get_screening_analytics,
            ("analytics", "get_candidate_skill_analytics"): ana_srv.get_candidate_skill_analytics,
            ("calendar", "check_calendar_availability"): cal_srv.check_calendar_availability,
            ("calendar", "prepare_interview_event"): cal_srv.prepare_interview_event,
            ("calendar", "create_interview_event"): cal_srv.create_interview_event,
            ("calendar", "get_interview_event_status"): cal_srv.get_interview_event_status,
            ("email", "draft_interview_email"): email_srv.draft_interview_email,
            ("email", "send_interview_email"): email_srv.send_interview_email,
            ("email", "draft_custom_candidate_email"): email_srv.draft_custom_candidate_email,
            ("email", "send_custom_candidate_email"): email_srv.send_custom_candidate_email,
            ("email", "get_email_status"): email_srv.get_email_status,
        }

    def execute(
        self,
        task: PlannedTask,
        operation_id: str,
        auth_context: Optional[AuthContext] = None,
        approval_ref: Optional[str] = None,
        approved_operation_id: Optional[str] = None,
    ) -> TaskExecutionResult:
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        key = (task.mcp_server, task.tool_name)

        if key not in ALLOWED_MCP_TOOLS or key not in self._dispatch_table:
            return TaskExecutionResult(
                task_id=task.task_id,
                status="FAILED",
                error_code="DISALLOWED_TOOL",
                error_message=f"Tool '{task.mcp_server}.{task.tool_name}' is not allowlisted.",
                started_at=started_at,
            )

        if task.requires_authentication:
            if auth_context is None or not auth_context.is_authenticated:
                return TaskExecutionResult(
                    task_id=task.task_id,
                    status="BLOCKED_AUTH",
                    error_code="UNAUTHORIZED",
                    error_message="Authenticated HR context is required.",
                    started_at=started_at,
                )

        if task.requires_human_approval:
            if not approval_ref or approved_operation_id != operation_id:
                return TaskExecutionResult(
                    task_id=task.task_id,
                    status="PENDING_APPROVAL",
                    error_code="APPROVAL_REQUIRED",
                    error_message="Explicit HR approval bound to this operation_id is required.",
                    started_at=started_at,
                )

        kwargs = {**(getattr(task, "arguments", None) or {}), **(task.input_data or {})}
        extra_cids = kwargs.pop("_extra_candidate_ids", None) or []
        if task.requires_authentication and auth_context is not None:
            kwargs.setdefault("user_id", auth_context.user_id)
            kwargs.setdefault("user_role", auth_context.role)
        if task.requires_human_approval:
            kwargs["approval_ref"] = approval_ref
            kwargs.setdefault("operation_id", operation_id)

        try:
            fn = self._dispatch_table[key]
            out = fn(**kwargs)
            if extra_cids and isinstance(out, dict) and out.get("authorized") is not False:
                multi = [out]
                for ecid in extra_cids:
                    ek = {**kwargs, "candidate_id": ecid}
                    eout = fn(**ek)
                    if isinstance(eout, dict):
                        multi.append(eout)
                out = {"_multi": multi}
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            if isinstance(out, dict) and out.get("authorized") is False:
                return TaskExecutionResult(
                    task_id=task.task_id,
                    status="BLOCKED_AUTH",
                    output=out,
                    error_code="UNAUTHORIZED",
                    error_message=out.get("error", "Unauthorized"),
                    duration_ms=elapsed,
                    started_at=started_at,
                )
            if isinstance(out, dict) and out.get("error"):
                return TaskExecutionResult(
                    task_id=task.task_id,
                    status="FAILED",
                    output=out,
                    error_code="TOOL_ERROR",
                    error_message=str(out["error"]),
                    duration_ms=elapsed,
                    started_at=started_at,
                )
            return TaskExecutionResult(
                task_id=task.task_id,
                status="COMPLETED",
                output=out if isinstance(out, dict) else {"result": out},
                duration_ms=elapsed,
                started_at=started_at,
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return TaskExecutionResult(
                task_id=task.task_id,
                status="FAILED",
                error_code="EXECUTION_EXCEPTION",
                error_message=str(exc),
                duration_ms=elapsed,
                started_at=started_at,
            )

