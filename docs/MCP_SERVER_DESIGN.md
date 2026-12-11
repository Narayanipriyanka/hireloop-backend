# MCP Server Design

All 4 logical MCP servers use the official Python MCP SDK (`mcp`), wrap existing services, validate inputs with Pydantic, and enforce `AuthContext` before returning PII.

## 1. Recruitment MCP (`mcp_servers/recruitment_mcp.py`)
- **`search_candidates(name, skills, experience, min_score, job_id)`** → `CandidateSearchService.combined_search` (Public HR, no PII).
- **`get_candidate_profile(candidate_id)`** → `CandidateRetrievalService.get_candidate_profile` (Public HR, no PII).
- **`get_candidate_contact(candidate_id, auth_token)`** → `CandidateRetrievalService.get_candidate_contact_details` (Requires authenticated `HR_ADMIN` / `HR_RECRUITER`).
- **`compare_candidates(job_id, candidate_ids, run_id)`** → `CandidateComparisonService.compare_candidates_for_job` (Public HR).

## 2. Screening MCP (`mcp_servers/screening_mcp.py`)
- **`list_jobs()`** → `JobManagementService.list_jobs` (Public HR).
- **`get_job_requirements(job_id)`** → `JobManagementService.get_job_requirements` (Public HR).
- **`get_screening_run(run_id)`** → `DatabaseService.load_screening_result` (Public HR).
- **`run_screening(job_description_text, resume_paths)`** → `ScreeningService.screen_resumes` (Requires `HR_RECRUITER` + explicit HITL confirmation).

## 3. Knowledge MCP (`mcp_servers/knowledge_mcp.py`)
- **`semantic_resume_search(query, candidate_id, top_k)`** → `ResumeRetriever.retrieve` (Public HR, candidate-isolated).
- **`query_knowledge_graph(entity, relation)`** → `KnowledgeGraphService.query` (Public HR).
- **`recall_recruiter_memory(user_id, query)`** → `Mem0Service.search` (Scoped to authenticated `user_id`).

## 4. Analytics MCP (`mcp_servers/analytics_mcp.py`)
- **`get_recruitment_summary()`** → `RecruitmentAnalyticsService.get_recruitment_summary` (Public HR).
- **`get_job_statistics()`** → `RecruitmentAnalyticsService.get_job_statistics` (Public HR).
- **`get_score_distribution()`** → `RecruitmentAnalyticsService.get_candidate_score_distribution` (Public HR).

