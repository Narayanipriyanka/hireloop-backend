# AI Engineering Target Architecture

## 1. Guiding Principles
- **Reuse First**: All new layers (FastAPI, MCP servers, Planner, Knowledge Graph, Mem0) wrap existing `ScreeningService`, `DatabaseService`, `services/ops/`, and `ResumeRetriever` without duplicating business logic or modifying `data/chromadb/` or `data/recruitment.db`.
- **Local-First & Lightweight**: Runs on Windows with local Ollama (`llama3.2:1b`, `nomic-embed-text`), SQLite, and ChromaDB. Heavy optional components (Mem0, FastAPI, MCP servers) use **lazy initialization** so they do not all need to run simultaneously.

## 2. Layered Architecture

```mermaid
flowchart TB
    subgraph Clients["Client Interfaces"]
        UI["Streamlit UI (app.py)"]
        API["FastAPI REST Layer (api/main.py)"]
        MCPClient["MCP Client"]
    end

    subgraph Agents["Multi-Agent & Planning Layer"]
        Planner["LangGraph Planner & Handoffs"]
        ScreenWF["Existing ScreeningWorkflow"]
        AssistWF["Existing RecruiterAssistantWorkflow"]
    end

    subgraph MCP["Logical MCP Servers (mcp_servers/)"]
        MCPRec["Recruitment MCP"]
        MCPScreen["Screening MCP"]
        MCPKnow["Knowledge MCP"]
        MCPAna["Analytics MCP"]
    end

    subgraph Services["Existing Core Services (Reused)"]
        Ops["services/ops/ (5 Ops Services)"]
        ScreenSvc["ScreeningService"]
        DB["DatabaseService (data/recruitment.db)"]
        RAG["ResumeRetriever (data/chromadb/)"]
    end

    subgraph Knowledge["Extended Knowledge & Governance"]
        KG["NetworkX Knowledge Graph"]
        Mem0["Mem0 Local Memory (Lazy)"]
        Guard["Auth & Guardrails + HITL"]
        Obs["Observability & Evals"]
    end

    UI & API --> Planner
    Planner --> ScreenWF & AssistWF
    AssistWF --> MCPClient --> MCPRec & MCPScreen & MCPKnow & MCPAna
    MCPRec & MCPAna --> Ops
    MCPScreen --> ScreenSvc
    MCPKnow --> RAG & KG & Mem0
    Ops --> DB & RAG
    Planner --> Guard & Obs
```

