# Building Block Coverage Matrix

| Building Block | Status | Existing Reusable Components | Missing / To Implement | Dependencies Required | Complexity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MCP Servers & Client** | Missing | `services/ops/`, `ScreeningService`, `DatabaseService` | Python MCP SDK servers (`recruitment`, `screening`, `knowledge`, `analytics`) + MCP client bridge | `mcp` (Python MCP SDK) | Medium |
| **REST APIs (FastAPI)** | Missing | `ScreeningService`, `services/ops/`, Pydantic schemas | FastAPI app (`api/main.py`), auth middleware, `/screen`, `/candidates`, `/jobs`, `/analytics` | `fastapi`, `uvicorn` | Low–Medium |
| **RAG & Vector Search** | Already Implemented | `EmbeddingService`, `VectorStore` (`data/chromadb/`), `ResumeRetriever` | Cross-candidate hybrid reranking (optional) | None (uses existing `chromadb`, `ollama`) | Low |
| **Mem0 Memory** | Missing | `ConversationContext`, `DatabaseService` | `services/memory/mem0_service.py` (local Qdrant/Chroma + Ollama backend, lazy-loaded) | `mem0ai` (optional/lazy) | Medium |
| **Knowledge Graph** | Missing | `CandidateProfile`, `JobDescription`, `evaluations` | Lightweight local graph (`networkx` + SQLite/JSON persistence) linking candidates, skills, jobs | `networkx` | Medium |
| **Planner & Multi-Agent Handoffs** | Partially Implemented | `ScreeningWorkflow`, `RecruiterAssistantWorkflow` (LangGraph) | Explicit `PlannerAgent` + dynamic agent handoffs | None (`langgraph` already installed) | Medium |
| **Agent Evaluations (Evals)** | Partially Implemented | `unittest` suite (73 tests) | Automated LLM/RAG eval harness (groundedness, citation accuracy, latency) | None (`unittest` + JSONL) | Medium |
| **Security & Guardrails** | Partially Implemented | `AuthContext`, parameterized SQL, PII-free `ConversationContext` | Real login/JWT/session auth provider, input/output guardrail middleware | `pyjwt` or session auth | Medium |
| **Human Approval (HITL)** | Partially Implemented | Non-autonomous scoring notice | LangGraph `interrupt()` / UI approval queue for shortlist, email, calendar | None (`langgraph` already installed) | Medium |
| **Observability** | Partially Implemented | `ExecutionMetrics`, `audit_logs` table | Structured JSONL trace exporter + lightweight local dashboard | None | Low–Medium |

