# AI Resume Screening — Backend

Independent FastAPI + LangGraph + ChromaDB backend service.

## Local Development
```bash
python -m venv venv
./venv/Scripts/activate
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

## Independent Deployment
- **Container**: `docker build -t ai-resume-backend . && docker run -p 8000:8000 ai-resume-backend`
- **Terraform**: See `terraform/` for cloud infrastructure provisioning.
