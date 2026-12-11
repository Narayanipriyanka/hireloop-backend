"""
LangGraph State for Phase 5: Centralized Recruitment Operations Workflow.
"""
from typing import Any, Dict, List, Optional, TypedDict

from schemas.planner_schema import RecruitmentExecutionPlan, TaskExecutionResult
from services.ops import AuthContext


class OperationsState(TypedDict):
    user_question: str
    operation_id: str
    auth_context: Optional[AuthContext]
    approval_ref: Optional[str]
    approved_operation_id: Optional[str]
    plan: Optional[RecruitmentExecutionPlan]
    task_results: Dict[str, TaskExecutionResult]
    final_status: str
    final_answer: str
    errors: List[str]

