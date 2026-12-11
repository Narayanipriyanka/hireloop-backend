# AIDLC & Context Management Control Hub

## 1. Repository & Deployment Separation
- `backend/` — Independent Git repo, FastAPI REST API, `Dockerfile`, `terraform/`
- `frontend/` — Independent Git repo, React + TypeScript + Vite, `Dockerfile`, `terraform/`

## 2. Context Management Strategy
- Keep domain modules small and single-purpose (`api/`, `services/`, `rag/`, `components/`).
- Document architectural decisions and API contracts in `README.md` and `docs/` so new developers and AI assistants do not need to load the entire codebase into context.
- Use typed interfaces (`frontend/src/types/recruitment.ts` and `backend/schemas/`) as the source of truth between frontend and backend.
