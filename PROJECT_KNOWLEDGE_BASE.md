# AI Recruitment Operations Portal — Project Knowledge Base & Architecture

This document serves as the **context base and knowledge base** for the existing codebase, technologies, databases, RAG pipeline, agents, MCP servers, and verified end-to-end workflows.

---

## 1. Technology Stack & Implementation Map

| Technology | Purpose | Where Implemented |
| :--- | :--- | :--- |
| **Streamlit** | Multi-page Enterprise SaaS Web UI, sidebar navigation, floating chatbot FAB, session state | `app.py`, `ui/styles.py`, `ui/auth_landing.py`, `ui/portal_dashboard.py`, `ui/recruiter_assistant.py`, `ui/dashboard.py`, `ui/upload_section.py`, `ui/results_section.py`, `ui/candidate_details.py`, `ui/comparison.py`, `ui/recruitment_ops.py`, `ui/report_download.py` |
| **LangGraph (`StateGraph`)** | Stateful multi-step orchestration with conditional routing & Human-in-the-Loop (HITL) approval gates | `workflows/recruitment_operations/operations_workflow.py`, `workflows/recruiter_assistant/assistant_workflow.py`, `workflows/screening_workflow.py` |
| **LangChain Core** | Prompting/agent abstractions & schema compatibility | `utils/compat.py`, `workflows/` |
| **Ollama (`llama3.2:1b`, `nomic-embed-text`)** | Local LLM inference and local text embeddings | `services/llm_service.py`, `rag/` |
| **ChromaDB** | Vector database for resume chunk embeddings and semantic/candidate-isolated retrieval | `rag/`, `inspect_chroma.py`, `inspect_existing_chroma.py` |
| **SQLite** | Operational relational DB, OAuth state/PKCE store, encrypted Google token store | `services/db_service.py`, `services/auth_service.py`, `services/google_oauth_service.py` |
| **AWS Cognito (OIDC + PKCE S256 + JWKS)** | Enterprise HR authentication & role-based access control (`HR_VIEWER`, `HR_RECRUITER`, `HR_ADMIN`, `SUPER_ADMIN`) | `services/auth_service.py`, `ui/auth_landing.py`, `app.py` |
| **Google OAuth 2.0 + Fernet (`cryptography`)** | Per-HR-user Google Calendar & Gmail authorization with offline refresh tokens encrypted at rest | `services/google_oauth_service.py`, `ui/portal_dashboard.py`, `app.py` |
| **Google Calendar API (`httpx`)** | Live FreeBusy availability checks, event creation, Google Meet (`conferenceDataVersion=1`), and attendee invites (`sendUpdates="all"`) | `services/google_calendar_service.py`, `mcp_servers/calendar_server.py` |
| **Gmail / Email Service** | Candidate email invitations | `services/email_service.py`, `mcp_servers/email_server.py` |
| **PyPDF & python-docx** | Resume & job description document parsing | `ingestion/` |
| **Pydantic** | Strict typed schemas for plans, tasks, execution results, and API/MCP payloads | `schemas/planner_schema.py`, `schemas/` |
| **Pytest** | Automated unit & integration test suite | `tests/` |

---

## 2. Databases & Persistent Storage

1. **Operational Database (`data/recruitment.db`)** — Managed by `services/db_service.py`:
   - Stores candidate profiles (`candidates` table with `candidate_id`, `full_name`, `email`, `phone`, `location`, `profile_json`), screening results, and `interview_proposals` (tracking `proposal_id`, `operation_id`, `status`, `calendar_event_id`, `event_url`, `meet_link`).
2. **Vector Database (`chroma_db/`)** — Managed by `rag/`:
   - Stores chunked resume text and embeddings (`nomic-embed-text`) with `candidate_id`, `source_filename`, and `page_number` metadata for grounded retrieval.
3. **Cognito OAuth Transactions (`data/oauth_transactions.db`)** — Managed by `services/auth_service.py`:
   - Stores short-lived, single-use PKCE `code_verifier`, `state`, and `nonce` so login flows survive Streamlit WebSocket resets.
4. **Google Workspace Tokens (`data/google_oauth_tokens.db`)** — Managed by `services/google_oauth_service.py`:
   - `google_oauth_states`: Pending Google OAuth `state` mapped to `user_id`.
   - `google_oauth_tokens`: Fernet-encrypted `access_token` and `refresh_token` per `user_id` (key stored in `data/.google_token_key` or `GOOGLE_TOKEN_ENCRYPTION_KEY`).

---

## 3. How RAG (Retrieval-Augmented Generation) Is Used

- **Ingestion & Indexing (`ingestion/`, `rag/`):** Resumes (PDF/DOCX) are parsed, split into chunks with page-level metadata, embedded using Ollama `nomic-embed-text`, and stored in ChromaDB.
- **Candidate Search & Q&A (`services/ops/candidate_retrieval_service.py`, `mcp_servers/knowledge_server.py`):** Queries retrieve top-$k$ matching resume chunks from ChromaDB, grounded to specific `candidate_id`s and source files.
- **Verified Email Extraction for Scheduling ([`calendar_server.py`](file:///C:/Users/naray/Documents/ai-resume-screening/mcp_servers/calendar_server.py#L86)):** Before creating a calendar event, [`prepare_interview_event`](file:///C:/Users/naray/Documents/ai-resume-screening/mcp_servers/calendar_server.py#L86) queries the retriever (`query="email contact"`, `candidate_id=...`) to verify the candidate's email address directly from their original resume evidence.

---

## 4. How a Prompt Works End-to-End

When an HR user submits a prompt in **💬 Recruiter AI Assistant** ([`ui/recruiter_assistant.py`](file:///C:/Users/naray/Documents/ai-resume-screening/ui/recruiter_assistant.py#L132)), e.g.:
> *"schedule an interview tomorrow at 11AM Asia/Kolkata with Narayani with google meet link"*

1. **UI Entry ([`ui/recruiter_assistant.py`](file:///C:/Users/naray/Documents/ai-resume-screening/ui/recruiter_assistant.py#L132)):**
   - Sends the prompt and `st.session_state["auth_context"]` to [`RecruitmentOperationsWorkflow.run`](file:///C:/Users/naray/Documents/ai-resume-screening/workflows/recruitment_operations/operations_workflow.py#L105).
2. **Planning ([`PlannerAgent.build_plan`](file:///C:/Users/naray/Documents/ai-resume-screening/agents/planner/planner_agent.py#L130)):**
   - `classify_intent` identifies `OperationType.INTERVIEW_SCHEDULING`.
   - Parses date/time (`tomorrow`, `11AM`), timezone (`Asia/Kolkata` / `IST`), and candidate name (`Narayani`).
   - Queries `candidates.full_name` in `data/recruitment.db` to resolve `candidate_id` and `candidate_name`.
   - Builds a 3-step `RecruitmentExecutionPlan`:
     - `t1_check_avail` (`execution_order=1`): [`calendar.check_calendar_availability`](file:///C:/Users/naray/Documents/ai-resume-screening/mcp_servers/calendar_server.py#L45)
     - `t2_prepare_event` (`execution_order=2`, depends on `t1_check_avail`): [`calendar.prepare_interview_event`](file:///C:/Users/naray/Documents/ai-resume-screening/mcp_servers/calendar_server.py#L86)
     - `t2_create_event` (`execution_order=3`, depends on `t2_prepare_event`, `requires_human_approval=True`): [`calendar.create_interview_event`](file:///C:/Users/naray/Documents/ai-resume-screening/mcp_servers/calendar_server.py#L155)
3. **Execution ([`SupervisorAgent.execute_plan`](file:///C:/Users/naray/Documents/ai-resume-screening/agents/planner/supervisor_agent.py#L22) & [`TaskExecutor.execute`](file:///C:/Users/naray/Documents/ai-resume-screening/agents/planner/task_executor.py#L51)):**
   - `SupervisorAgent.execute_plan` runs tasks by `execution_order`, checking dependencies.
   - `TaskExecutor.execute` enforces:
     - Tool allowlist (`ALLOWED_MCP_TOOLS`)
     - HR authentication (`auth_context.is_authenticated`)
     - HITL approval gate (`approval_ref` + `approved_operation_id == operation_id`)
   - `t1_check_avail` and `t2_prepare_event` execute immediately.
   - `t2_create_event` pauses with `status="PENDING_APPROVAL"`.
4. **Human-in-the-Loop (HITL) Approval ([`ui/recruiter_assistant.py`](file:///C:/Users/naray/Documents/ai-resume-screening/ui/recruiter_assistant.py#L143)):**
   - The UI stores `pending_hr_operation` in `st.session_state` and displays **✅ Approve & Execute** / **❌ Cancel Operation** buttons (and also accepts chat replies like `approved`, `approve`, `yes`, `confirm`, `proceed`).
   - On approval, [`RecruitmentOperationsWorkflow.run`](file:///C:/Users/naray/Documents/ai-resume-screening/workflows/recruitment_operations/operations_workflow.py#L105) resumes with `existing_results`, `approval_ref`, and `approved_operation_id`.
   - [`SupervisorAgent.execute_plan`](file:///C:/Users/naray/Documents/ai-resume-screening/agents/planner/supervisor_agent.py#L62) injects `proposal_id` from `t2_prepare_event` into `t2_create_event`, and [`GoogleCalendarService.create_interview_event`](file:///C:/Users/naray/Documents/ai-resume-screening/services/google_calendar_service.py#L211) creates the live Google Calendar event with a Google Meet link and sends the invite to both the HR organizer and the candidate.

---

## 5. Agents & MCP Servers

- **Planner & Execution Agents (`agents/planner/`):**
  - `PlannerAgent` (`planner_agent.py`): Intent classification, entity/time/timezone extraction, and DAG task planning.
  - `SupervisorAgent` (`supervisor_agent.py`): Dependency-aware execution, parallelization of read-only tasks, and data wiring between dependent tasks.
  - `TaskExecutor` (`task_executor.py`): Allowlist enforcement, auth/RBAC checks, HITL approval enforcement, and timing/error capture.
- **MCP Servers (`mcp_servers/`):**
  - `calendar_server.py`: `check_calendar_availability`, `get_calendar_events`, `prepare_interview_event`, `create_interview_event`, `get_interview_event_status`.
  - `email_server.py`: Email invitation tools.
  - `knowledge_server.py`: RAG-backed candidate knowledge retrieval.
  - `screening_server.py`: Resume screening & candidate comparison tools.
  - `recruitment_server.py`: Recruitment operations tools.
  - `analytics_server.py`: Recruitment analytics tools.

---

## 6. Verified Working Features (Manual HR Testing & Automated Tests)

### Verified by Manual HR Testing in the Web App
- **Cognito OIDC Login & RBAC:** Google Sign-In via AWS Cognito PKCE lands on the authenticated portal.
- **Google Calendar & Gmail OAuth:** Connecting in **Settings** (`http://localhost:8501/`) completes token exchange, stores encrypted refresh tokens, and redirects to the dashboard with a success banner.
- **Candidate Search:** Searching candidates via RAG/DB works in the Recruiter AI Assistant.
- **Live Interview Scheduling + Google Meet:** Prompting *"schedule an interview tomorrow at 11AM Asia/Kolkata with Narayani with google meet link"* checks live availability, prepares the proposal, pauses for HR approval, and—upon clicking **✅ Approve & Execute** or replying `approved`—creates the Google Calendar event at 11:00 AM `Asia/Kolkata` with a generated **Google Meet link** and sends invites to both calendars.
- **UI & Navigation:** Light/Dark mode legible typography, sidebar button navigation, and floating bottom-right chatbot button (`💬`) navigating to **💬 Recruiter AI Assistant** without losing session state.

### Verified by Automated Code Tests
- Command: `.\venv\Scripts\python.exe -m pytest tests -p no:cacheprovider -q`
- Latest full-suite run: **198 passed, 24 subtests passed** (covering OAuth, RBAC, planner, supervisor, HITL approval gates, calendar, screening, and RAG).

---

## 7. Feature-by-Feature Building Blocks Matrix

| Feature | RAG (ChromaDB + Ollama) | MCP Servers | Multi-Agents | Knowledge Graph / Relationships | Workflow & Storage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Resume Upload & Ingestion** | Chunks PDF/DOCX & embeds with `nomic-embed-text` into `chroma_db/` | — | Extraction / Parsing | Candidate ↔ Document ↔ Skill links | `ingestion/`, `rag/`, `data/recruitment.db` |
| **2. AI Resume Screening & Scoring** | Retrieves relevant resume evidence chunks | `screening_server.py` | Screening & Evaluation Agents | Candidate ↔ Job Requirement match | `workflows/screening_workflow.py`, `services/screening_service.py` |
| **3. Candidate Comparison** | Evidence-backed skill & gap retrieval | `screening_server.py` | `ComparisonAgent` | Cross-candidate skill/score comparison | `ui/comparison.py`, `workflows/recruiter_assistant/assistant_workflow.py` |
| **4. Conversational Recruiter Assistant (Q&A)** | `ResumeRetriever` queries `chroma_db/` for address, education, percentage/GPA, skills, projects | `knowledge_server.py` | `QueryUnderstandingAgent`, `RetrievalAgent`, `EvidenceVerificationAgent`, `ResponseGenerationAgent` | `search_knowledge_relationships` (`knowledge_server.py`) | `workflows/recruiter_assistant/assistant_workflow.py`, `ui/recruiter_assistant.py` |
| **5. Live Interview Scheduling + Google Meet** | Verifies candidate email from resume chunks in `chroma_db/` | `calendar_server.py` | `PlannerAgent`, `SupervisorAgent`, `TaskExecutor` | Candidate ↔ Interview Proposal ↔ Calendar Event | `workflows/recruitment_operations/operations_workflow.py`, `services/google_calendar_service.py` |
| **6. HR Email Drafting & Sending** | Verifies recipient email from resume chunks in `chroma_db/` | `email_server.py` | `PlannerAgent`, `SupervisorAgent`, `TaskExecutor` + `LLMService` (Ollama) | Candidate ↔ Job Description ↔ Email | `services/email_service.py`, `ui/recruiter_assistant.py` (HITL approval) |
| **7. Enterprise Auth & Google Workspace OAuth** | — | — | — | User ↔ Role (`RBAC`) ↔ Encrypted Google Tokens | `services/auth_service.py` (Cognito PKCE), `services/google_oauth_service.py` (Fernet) |
| **8. Portal Dashboard & Analytics** | — | `analytics_server.py` | — | Job ↔ Screening Run ↔ Candidate metrics | `ui/portal_dashboard.py`, `services/ops/` |
