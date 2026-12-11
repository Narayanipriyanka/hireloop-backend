"""
Pydantic schemas for Phase 5: AI Recruitment Operations Planner & Supervisor.
Enforces strict allowlists for MCP servers/tools and typed task dependencies.
"""
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class OperationType(str, Enum):
    CANDIDATE_SEARCH = "candidate_search"
    CANDIDATE_PROFILE = "candidate_profile"
    CANDIDATE_CONTACT = "candidate_contact"
    CANDIDATE_COMPARISON = "candidate_comparison"
    JOB_ANALYSIS = "job_analysis"
    CANDIDATE_SCREENING = "candidate_screening"
    SCREENING_HISTORY = "screening_history"
    SCREENING_EXPLANATION = "screening_explanation"
    RECRUITMENT_ANALYTICS = "recruitment_analytics"
    INTERVIEW_SCHEDULING = "interview_scheduling"
    INTERVIEW_EMAIL = "interview_email"
    MULTI_STEP_RECRUITMENT = "multi_step_recruitment"
    UNKNOWN = "unknown"


# Strict allowlist: (mcp_server, tool_name) -> specialist_agent
ALLOWED_MCP_TOOLS: Dict[tuple, str] = {
    ("recruitment", "search_candidates"): "RecruitmentSpecialist",
    ("recruitment", "get_candidate_profile"): "RecruitmentSpecialist",
    ("recruitment", "get_candidate_contact"): "RecruitmentSpecialist",
    ("recruitment", "list_jobs"): "RecruitmentSpecialist",
    ("recruitment", "get_screening_history"): "RecruitmentSpecialist",
    ("recruitment", "resolve_candidate_identity"): "RecruitmentSpecialist",
    ("screening", "analyze_job_description"): "ScreeningSpecialist",
    ("screening", "get_candidate_screening_result"): "ScreeningSpecialist",
    ("screening", "compare_candidate_screening_results"): "ScreeningSpecialist",
    ("screening", "get_job_screening_summary"): "ScreeningSpecialist",
    ("screening", "explain_candidate_score"): "ScreeningSpecialist",
    ("knowledge", "search_resume_knowledge"): "KnowledgeSpecialist",
    ("knowledge", "retrieve_candidate_evidence"): "KnowledgeSpecialist",
    ("knowledge", "verify_candidate_information"): "KnowledgeSpecialist",
    ("knowledge", "search_knowledge_relationships"): "KnowledgeSpecialist",
    ("analytics", "get_recruitment_overview"): "AnalyticsSpecialist",
    ("analytics", "get_job_analytics"): "AnalyticsSpecialist",
    ("analytics", "get_screening_analytics"): "AnalyticsSpecialist",
    ("analytics", "get_candidate_skill_analytics"): "AnalyticsSpecialist",
    ("calendar", "check_calendar_availability"): "InterviewOperationsSpecialist",
    ("calendar", "prepare_interview_event"): "InterviewOperationsSpecialist",
    ("calendar", "create_interview_event"): "InterviewOperationsSpecialist",
    ("calendar", "get_interview_event_status"): "InterviewOperationsSpecialist",
    ("email", "draft_interview_email"): "InterviewOperationsSpecialist",
    ("email", "send_interview_email"): "InterviewOperationsSpecialist",
    ("email", "draft_custom_candidate_email"): "InterviewOperationsSpecialist",
    ("email", "send_custom_candidate_email"): "InterviewOperationsSpecialist",
    ("email", "get_email_status"): "InterviewOperationsSpecialist",
}


class OperationIntent(BaseModel):
    operation_type: OperationType = OperationType.UNKNOWN
    description: str = ""
    requested_entities: Dict[str, Any] = Field(default_factory=dict)
    requested_fields: List[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    requires_clarification: bool = False
    clarification_questions: List[str] = Field(default_factory=list)


class PlannedTask(BaseModel):
    task_id: str
    agent_name: str
    mcp_server: str
    tool_name: str
    input_data: Dict[str, Any] = Field(default_factory=dict)
    dependencies: List[str] = Field(default_factory=list)
    execution_order: int = 1
    requires_authentication: bool = False
    requires_human_approval: bool = False
    status: str = "PENDING"

    @field_validator("tool_name")
    @classmethod
    def validate_allowlisted_tool(cls, v: str, info) -> str:
        server = info.data.get("mcp_server")
        if server and (server, v) not in ALLOWED_MCP_TOOLS:
            raise ValueError(f"Tool '{server}.{v}' is not in ALLOWED_MCP_TOOLS.")
        return v


class TaskExecutionResult(BaseModel):
    task_id: str
    status: str  # COMPLETED, FAILED, BLOCKED_AUTH, PENDING_APPROVAL
    output: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    duration_ms: float = 0.0
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RecruitmentExecutionPlan(BaseModel):
    operation_id: str
    intent: OperationIntent
    tasks: List[PlannedTask] = Field(default_factory=list)
    overall_status: str = "PLANNED"
    approval_required: bool = False
    approval_status: str = "NOT_REQUIRED"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

