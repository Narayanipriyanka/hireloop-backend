# Implementation Roadmap

## Phase 4: FastAPI Layer & Real Authentication
- **Create**: `api/main.py`, `services/auth_service.py`
- **Modify**: `app.py`, `ui/recruiter_assistant.py` (wire real session `AuthContext`)
- **Dependencies**: `fastapi`, `uvicorn`, `pyjwt`
- **Tests**: API endpoint tests + unauthorized PII rejection tests.
- **Risk**: Low — existing Streamlit pages remain intact.

## Phase 5: Python MCP Servers & Client Bridge
- **Create**: `mcp_servers/recruitment_mcp.py`, `mcp_servers/screening_mcp.py`, `mcp_servers/knowledge_mcp.py`, `mcp_servers/analytics_mcp.py`, `services/mcp_client.py`
- **Dependencies**: `mcp`
- **Tests**: Mocked MCP tool invocation & schema validation tests.
- **Risk**: Low — pure wrapper around `services/ops/` and `ScreeningService`.

## Phase 6: Knowledge Graph & Lazy Mem0 Integration
- **Create**: `knowledge_graph/graph_service.py` (`networkx`), `services/memory/mem0_service.py` (lazy-loaded)
- **Dependencies**: `networkx`, `mem0ai` (optional)
- **Tests**: Graph entity/relation tests + tenant-isolated memory tests.
- **Risk**: Low–Medium — lazy initialization prevents memory bloat on local Windows laptop.

## Phase 7: Planner, Guardrails, HITL & Observability/Evals
- **Create**: `agents/planner_agent.py`, `observability/tracer.py`, `evals/eval_runner.py`
- **Modify**: `workflows/recruiter_assistant/assistant_workflow.py` (optional planner handoffs)
- **Tests**: End-to-end eval suite, guardrail injection tests, HITL gate tests.
- **Risk**: Low — existing deterministic fast path remains default.

