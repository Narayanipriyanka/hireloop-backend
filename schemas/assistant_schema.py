"""
Pydantic schemas for Phase 3: Conversational Recruiter Assistant.
Strictly excludes candidate PII from assistant state, citations, and responses.
"""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AssistantIntent(str, Enum):
    SEARCH_CANDIDATES = "search_candidates"
    COMPARE_CANDIDATES = "compare_candidates"
    CANDIDATE_PROFILE = "candidate_profile"
    EXPLAIN_SCORE = "explain_score"
    SCREENING_HISTORY = "screening_history"
    JOB_QUERY = "job_query"
    ANALYTICS = "analytics"
    CLARIFICATION_NEEDED = "clarification_needed"
    UNKNOWN = "unknown"


class QueryPlan(BaseModel):
    """Structured query plan produced by QueryUnderstandingAgent."""
    intent: AssistantIntent = Field(default=AssistantIntent.UNKNOWN)
    raw_question: str = Field(default="")
    candidate_names: List[str] = Field(default_factory=list)
    candidate_ids: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    experience_keyword: Optional[str] = Field(default=None)
    min_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    max_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    job_title: Optional[str] = Field(default=None)
    job_id: Optional[str] = Field(default=None)
    semantic_query: Optional[str] = Field(default=None)
    top_n: Optional[int] = Field(default=None, ge=1)
    reference_indices: List[int] = Field(default_factory=list)
    requested_fields: List[str] = Field(default_factory=list)
    is_ambiguous: bool = Field(default=False)
    clarification_prompt: Optional[str] = Field(default=None)
    used_llm: bool = Field(default=False)
    # Phase 2: Robust Query Understanding extensions (backward-compatible)
    expected_result_count: Optional[int] = Field(default=None, ge=0)
    requested_projects: List[str] = Field(default_factory=list)
    aliases: Dict[str, List[str]] = Field(default_factory=dict)
    entity_types: Dict[str, str] = Field(default_factory=dict)
    requested_attributes: List[str] = Field(default_factory=list)
    comparison_criteria: List[str] = Field(default_factory=list)
    retrieval_tasks: List[Dict[str, Any]] = Field(default_factory=list)
    requires_clarification: bool = Field(default=False)
    clarification_reason: Optional[str] = Field(default=None)


class ResolvedEntity(BaseModel):
    """A single candidate entity resolved to an authoritative SQLite record."""
    original_query: str
    candidate_id: str
    resolved_name: str
    resolution_method: str  # exact_id, exact_name, alias, unique_first_name, fuzzy
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: str = Field(default="resolved")


class UnresolvedEntity(BaseModel):
    """A candidate name or ID that could not be matched to any record."""
    original_query: str
    status: str = Field(default="unresolved")
    reason: str = Field(default="No matching candidate record found.")


class AmbiguousEntity(BaseModel):
    """A candidate name that matched multiple plausible records."""
    original_query: str
    status: str = Field(default="ambiguous")
    possible_matches: List[Dict[str, Any]] = Field(default_factory=list)
    clarification_required: bool = Field(default=True)


class EntityResolutionResult(BaseModel):
    """Complete Phase 3 entity resolution output preserving every requested entity."""
    resolved: List[ResolvedEntity] = Field(default_factory=list)
    unresolved: List[UnresolvedEntity] = Field(default_factory=list)
    ambiguous: List[AmbiguousEntity] = Field(default_factory=list)
    resolved_candidate_ids: List[str] = Field(default_factory=list)
    clarification_required: bool = Field(default=False)
    clarification_prompt: Optional[str] = Field(default=None)
    unauthorized: bool = Field(default=False)


class RetrievalTask(BaseModel):
    """Independent per-candidate, per-field retrieval task with status tracking."""
    task_id: str
    candidate_id: str
    candidate_name: str = Field(default="Unknown")
    original_query: str = Field(default="")
    field: str
    source: str = Field(default="sqlite")  # sqlite, chromadb, knowledge_graph, mcp
    status: str = Field(default="pending")  # pending, retrieved, not_found, ambiguous, unauthorized, failed
    value: Any = Field(default=None)
    evidence_ref: Optional[str] = Field(default=None)
    error: Optional[str] = Field(default=None)


class RetrievalCoverageReport(BaseModel):
    """Tracks task-level coverage vs successful value retrieval."""
    total_tasks: int = 0
    accounted_for: int = 0
    found_count: int = 0
    not_found_count: int = 0
    ambiguous_count: int = 0
    unauthorized_count: int = 0
    failed_count: int = 0
    tasks: List[RetrievalTask] = Field(default_factory=list)


class Citation(BaseModel):
    """Traceable evidence citation from persisted resume chunks or evaluations."""
    candidate_id: str
    candidate_name: str = Field(default="Unknown")
    requirement: Optional[str] = Field(default=None)
    quote: str
    source_file: str = Field(default="Unavailable")
    page_number: Optional[int] = Field(default=None)


class ExecutionMetrics(BaseModel):
    """Per-node execution timing and LLM usage observability."""
    query_understanding_ms: float = Field(default=0.0)
    retrieval_ms: float = Field(default=0.0)
    comparison_ms: float = Field(default=0.0)
    evidence_verification_ms: float = Field(default=0.0)
    response_generation_ms: float = Field(default=0.0)
    total_ms: float = Field(default=0.0)
    used_llm: bool = Field(default=False)


class AssistantResponse(BaseModel):
    """Final structured response returned to the Streamlit chat UI."""
    answer_text: str
    intent: AssistantIntent = Field(default=AssistantIntent.UNKNOWN)
    candidate_cards: List[Dict[str, Any]] = Field(default_factory=list)
    comparison_table: Optional[Dict[str, Any]] = Field(default=None)
    citations: List[Citation] = Field(default_factory=list)
    referenced_candidate_ids: List[str] = Field(default_factory=list)
    referenced_job_id: Optional[str] = Field(default=None)
    needs_clarification: bool = Field(default=False)
    metrics: ExecutionMetrics = Field(default_factory=ExecutionMetrics)


class ConversationContext(BaseModel):
    """Bounded conversation memory (no PII, only IDs and last intent)."""
    last_candidate_ids: List[str] = Field(default_factory=list)
    last_job_id: Optional[str] = Field(default=None)
    last_intent: Optional[AssistantIntent] = Field(default=None)

