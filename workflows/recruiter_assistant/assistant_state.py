"""
LangGraph State definition for Phase 3: Conversational Recruiter Assistant.
Maintains bounded conversation context without storing candidate PII.
"""
from typing import Any, Dict, List, Optional, TypedDict

from schemas.assistant_schema import (
    AssistantResponse,
    Citation,
    ConversationContext,
    EntityResolutionResult,
    ExecutionMetrics,
    QueryPlan,
)


class AssistantState(TypedDict):
    """Typed shared state for the Recruiter Assistant LangGraph workflow."""
    user_question: str
    conversation_context: ConversationContext
    query_plan: Optional[QueryPlan]
    entity_resolution: Optional[EntityResolutionResult]
    retrieved_data: Dict[str, Any]
    comparison_result: Optional[Dict[str, Any]]
    verified_claims: Dict[str, Any]
    citations: List[Citation]
    response: Optional[AssistantResponse]
    metrics: ExecutionMetrics
    errors: List[str]

