"""
LangGraph StateGraph Workflow for Phase 3: Conversational Recruiter Assistant.
Connects QueryUnderstandingAgent, RetrievalAgent, CandidateComparisonAgent,
EvidenceVerificationAgent, and ResponseGenerationAgent with per-node timing.
"""
import time
from typing import Any, Dict, Optional, Tuple

import utils.compat  # noqa: F401
from langgraph.graph import END, START, StateGraph

from agents.recruiter_assistant import (
    CandidateComparisonAgent,
    EntityResolutionAgent,
    EvidenceVerificationAgent,
    QueryUnderstandingAgent,
    RetrievalAgent,
    ResponseGenerationAgent,
)
from schemas.assistant_schema import (
    AssistantIntent,
    AssistantResponse,
    ConversationContext,
    ExecutionMetrics,
)
from workflows.recruiter_assistant.assistant_state import AssistantState


class RecruiterAssistantWorkflow:
    def __init__(
        self,
        query_agent: QueryUnderstandingAgent,
        retrieval_agent: RetrievalAgent,
        comparison_agent: CandidateComparisonAgent,
        verification_agent: EvidenceVerificationAgent,
        response_agent: ResponseGenerationAgent,
        entity_resolution_agent: Optional[EntityResolutionAgent] = None,
    ):
        self.query_agent = query_agent
        raw_auth = getattr(retrieval_agent, "auth_context", None)
        from services.ops import AuthContext
        auth_ctx = raw_auth if isinstance(raw_auth, AuthContext) else None
        self.entity_agent = entity_resolution_agent or EntityResolutionAgent(
            search_service=retrieval_agent.search_svc,
            auth_context=auth_ctx,
        )
        self.retrieval_agent = retrieval_agent
        self.comparison_agent = comparison_agent
        self.verification_agent = verification_agent
        self.response_agent = response_agent
        self.app = self._build_graph()

    def _node_query_understanding(self, state: AssistantState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        plan = self.query_agent.understand(
            question=state["user_question"],
            context=state.get("conversation_context"),
        )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = state["metrics"].model_copy(
            update={"query_understanding_ms": elapsed, "used_llm": plan.used_llm}
        )
        return {"query_plan": plan, "metrics": metrics}

    def _node_entity_resolution(self, state: AssistantState) -> Dict[str, Any]:
        plan = state["query_plan"]
        if plan is None:
            return {"entity_resolution": None}
        res = self.entity_agent.resolve(plan)
        updated_plan = plan.model_copy()
        if res.resolved_candidate_ids:
            updated_plan.candidate_ids = list(res.resolved_candidate_ids)
        if res.clarification_required and res.clarification_prompt:
            updated_plan.is_ambiguous = True
            updated_plan.clarification_prompt = res.clarification_prompt
        return {"entity_resolution": res, "query_plan": updated_plan}

    def _node_retrieval(self, state: AssistantState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        errors = list(state.get("errors", []))
        try:
            data = self.retrieval_agent.retrieve(state["query_plan"])
        except Exception as exc:
            errors.append(f"Retrieval error: {str(exc)}")
            data = {}
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = state["metrics"].model_copy(update={"retrieval_ms": elapsed})
        return {"retrieved_data": data, "errors": errors, "metrics": metrics}

    def _node_comparison(self, state: AssistantState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        errors = list(state.get("errors", []))
        data = state.get("retrieved_data", {})
        try:
            cmp_res = self.comparison_agent.compare(
                job_id=data.get("job_id"),
                candidate_ids=data.get("candidate_ids"),
            )
        except Exception as exc:
            errors.append(f"Comparison error: {str(exc)}")
            cmp_res = {"error": "Comparison failed due to an internal error.", "candidates": []}
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = state["metrics"].model_copy(update={"comparison_ms": elapsed})
        return {"comparison_result": cmp_res, "errors": errors, "metrics": metrics}

    def _node_evidence_verification(self, state: AssistantState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        errors = list(state.get("errors", []))
        try:
            verified, citations = self.verification_agent.verify(
                retrieved_data=state.get("retrieved_data", {}),
                comparison_result=state.get("comparison_result"),
            )
        except Exception as exc:
            errors.append(f"Verification error: {str(exc)}")
            verified, citations = {}, []
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = state["metrics"].model_copy(update={"evidence_verification_ms": elapsed})
        return {"verified_claims": verified, "citations": citations, "errors": errors, "metrics": metrics}

    def _node_response_generation(self, state: AssistantState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        metrics = state["metrics"]
        errors = list(state.get("errors", []))
        if errors:
            resp = AssistantResponse(
                answer_text=f"Unable to complete request safely: {'; '.join(errors)}",
                intent=state["query_plan"].intent if state.get("query_plan") else AssistantIntent.UNKNOWN,
                needs_clarification=True,
                metrics=metrics,
            )
        else:
            try:
                resp = self.response_agent.generate(
                    plan=state["query_plan"],
                    verified_data=state.get("verified_claims") or state.get("retrieved_data", {}),
                    citations=state.get("citations", []),
                    comparison_result=state.get("comparison_result"),
                    metrics=metrics,
                )
            except Exception as exc:
                resp = AssistantResponse(
                    answer_text=f"Response generation error: {str(exc)}",
                    intent=AssistantIntent.UNKNOWN,
                    needs_clarification=True,
                    metrics=metrics,
                )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        total = round(
            metrics.query_understanding_ms
            + metrics.retrieval_ms
            + metrics.comparison_ms
            + metrics.evidence_verification_ms
            + elapsed,
            2,
        )
        final_metrics = metrics.model_copy(
            update={"response_generation_ms": elapsed, "total_ms": total}
        )
        resp.metrics = final_metrics
        return {"response": resp, "metrics": final_metrics}

    @staticmethod
    def _route_after_query(state: AssistantState) -> str:
        plan = state.get("query_plan")
        if plan is None or plan.is_ambiguous:
            return "clarify"
        return "retrieve"

    @staticmethod
    def _route_after_retrieval(state: AssistantState) -> str:
        plan = state.get("query_plan")
        if plan and plan.intent == AssistantIntent.COMPARE_CANDIDATES:
            return "compare"
        return "verify"

    def _build_graph(self):
        builder = StateGraph(AssistantState)
        builder.add_node("query_understanding", self._node_query_understanding)
        builder.add_node("entity_resolution", self._node_entity_resolution)
        builder.add_node("retrieval", self._node_retrieval)
        builder.add_node("comparison", self._node_comparison)
        builder.add_node("evidence_verification", self._node_evidence_verification)
        builder.add_node("response_generation", self._node_response_generation)

        builder.add_edge(START, "query_understanding")
        builder.add_conditional_edges(
            "query_understanding",
            self._route_after_query,
            {"clarify": "response_generation", "retrieve": "entity_resolution"},
        )
        builder.add_conditional_edges(
            "entity_resolution",
            self._route_after_query,
            {"clarify": "response_generation", "retrieve": "retrieval"},
        )
        builder.add_conditional_edges(
            "retrieval",
            self._route_after_retrieval,
            {"compare": "comparison", "verify": "evidence_verification"},
        )
        builder.add_edge("comparison", "evidence_verification")
        builder.add_edge("evidence_verification", "response_generation")
        builder.add_edge("response_generation", END)
        return builder.compile()

    def run(
        self,
        user_question: str,
        conversation_context: Optional[ConversationContext] = None,
    ) -> Tuple[AssistantResponse, ConversationContext]:
        ctx = conversation_context or ConversationContext()
        initial_state: AssistantState = {
            "user_question": user_question,
            "conversation_context": ctx,
            "query_plan": None,
            "entity_resolution": None,
            "retrieved_data": {},
            "comparison_result": None,
            "verified_claims": {},
            "citations": [],
            "response": None,
            "metrics": ExecutionMetrics(),
            "errors": [],
        }
        final_state = self.app.invoke(initial_state)
        resp: AssistantResponse = final_state["response"]

        # Update bounded conversation context (IDs & intent only, zero PII)
        new_ctx = ConversationContext(
            last_candidate_ids=resp.referenced_candidate_ids or ctx.last_candidate_ids,
            last_job_id=resp.referenced_job_id or ctx.last_job_id,
            last_intent=resp.intent,
        )
        return resp, new_ctx

