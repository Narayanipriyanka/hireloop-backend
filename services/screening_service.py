from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import uuid
from pydantic import BaseModel, Field

from schemas.evaluation_schema import CandidateEvaluationReport
from ingestion.document_loader import DocumentLoader
from ingestion.resume_parser import ResumeParser, ResumeDocument
from ingestion.chunking import ResumeChunker
from rag.embedding_service import EmbeddingService
from rag.vector_store import VectorStore
from rag.retriever import ResumeRetriever
from services.db_service import DatabaseService
from services.llm_service import LLMService
from agents.resume_agent import ResumeExtractionAgent
from agents.job_agent import JobRequirementAgent
from agents.matching_agent import CandidateMatchingAgent
from agents.evaluation_agent import EvaluationReviewAgent
from workflows.screening_workflow import ScreeningWorkflow
from workflows.screening_state import ScreeningState

class ScreeningServiceResult(BaseModel):
    """Encapsulated result of the entire screening run."""
    reports: List[CandidateEvaluationReport] = Field(default_factory=list)
    total_resumes_processed: int = 0
    duplicates_skipped: int = 0
    errors: Dict[str, List[str]] = Field(default_factory=dict)
    execution_logs: List[str] = Field(default_factory=list)
    execution_duration_seconds: float = 0.0
    run_id: Optional[str] = None
    operation_id: Optional[str] = None


class ScreeningService:
    """
    Central orchestration service for AI Resume Screening.
    Encapsulates document ingestion, local vector DB indexing, and LangGraph workflow execution.
    Can be called directly from CLI, tests, or Streamlit frontend without leaking business logic.
    """

    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
        db_service: Optional[DatabaseService] = None,
    ):
        self.llm_service = llm_service or LLMService()
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()
        self.db_service = db_service or DatabaseService()
        self.retriever = ResumeRetriever(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service
        )
        self.resume_parser = ResumeParser()
        self.chunker = ResumeChunker()

        # Initialize the 4 Specialized Agents
        self.job_agent = JobRequirementAgent(llm_service=self.llm_service)
        self.resume_agent = ResumeExtractionAgent(llm_service=self.llm_service)
        self.matching_agent = CandidateMatchingAgent(
            retriever=self.retriever,
            llm_service=self.llm_service
        )
        self.evaluation_agent = EvaluationReviewAgent(llm_service=self.llm_service)

        # Initialize the LangGraph Workflow
        self.workflow = ScreeningWorkflow(
            job_agent=self.job_agent,
            resume_agent=self.resume_agent,
            matching_agent=self.matching_agent,
            evaluation_agent=self.evaluation_agent,
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
            chunker=self.chunker
        )

    def screen_resumes(
        self,
        job_description_input: Union[str, bytes, Path],
        resume_inputs: List[Dict[str, Any]],
        jd_filename: str = "job_description.txt",
        operation_id: Optional[str] = None,
    ) -> ScreeningServiceResult:
        """
        Main execution endpoint.
        - job_description_input: raw text, file path, or bytes.
        - resume_inputs: list of dicts with keys: 'content' (bytes or Path), 'filename' (str).
        """
        logs: List[str] = []
        errors: Dict[str, List[str]] = {}

        # 1. Validate & Load Job Description
        try:
            if isinstance(job_description_input, (str, Path)) and Path(str(job_description_input)).exists():
                jd_text = ResumeParser.load_job_description(job_description_input)
            elif isinstance(job_description_input, bytes):
                jd_text = ResumeParser.load_job_description(job_description_input, filename=jd_filename)
            elif isinstance(job_description_input, str):
                jd_text = job_description_input.strip()
            else:
                jd_text = ""
        except Exception as e:
            jd_text = ""
            errors.setdefault("global", []).append(f"Failed to load Job Description: {str(e)}")

        if not jd_text:
            errors.setdefault("global", []).append("Job Description text is empty. Cannot perform screening.")
            return ScreeningServiceResult(
                reports=[],
                total_resumes_processed=0,
                duplicates_skipped=0,
                errors=errors,
                execution_logs=["Screening aborted: Job Description is empty."]
            )

        # 2. Ingest & Parse Resume Documents with Duplicate Detection
        self.resume_parser.reset_session()
        parsed_resumes: List[ResumeDocument] = []

        for item in resume_inputs:
            content = item.get("content")
            filename = item.get("filename", "unknown_resume.pdf")
            try:
                res = self.resume_parser.parse_single_resume(content=content, filename=filename)
                if res is not None:
                    if res.error:
                        errors.setdefault(res.candidate_id, []).append(f"Document warning/error: {res.error}")
                    parsed_resumes.append(res)
            except Exception as ex:
                errors.setdefault("global", []).append(f"Failed parsing file '{filename}': {str(ex)}")

        duplicates_skipped = self.resume_parser.session.duplicates_skipped

        if not parsed_resumes:
            errors.setdefault("global", []).append("No valid resume documents provided to evaluate.")
            return ScreeningServiceResult(
                reports=[],
                total_resumes_processed=0,
                duplicates_skipped=duplicates_skipped,
                errors=errors,
                execution_logs=["Screening aborted: No valid candidate resumes to evaluate."]
            )

        # 3. Execute LangGraph Workflow
        import time
        start_wf = time.time()
        workflow_final_state = self.workflow.run(
            job_description_text=jd_text,
            resume_documents=parsed_resumes
        )
        duration_wf = round(time.time() - start_wf, 2)

        # Merge errors and logs
        for k, err_list in workflow_final_state.get("errors", {}).items():
            errors.setdefault(k, []).extend(err_list)

        execution_logs = workflow_final_state.get("execution_logs", [])
        reports = workflow_final_state.get("evaluation_reports", [])
        op_id = operation_id or str(uuid.uuid4())
        persisted_run_id: Optional[str] = None

        try:
            candidate_profiles = workflow_final_state.get("candidate_profiles", {})
            candidate_records = [
                {
                    "candidate_id": doc.candidate_id,
                    "content_hash": doc.content_hash,
                    "source_filename": doc.source_filename,
                    "profile": candidate_profiles.get(doc.candidate_id),
                }
                for doc in parsed_resumes
            ]
            persisted_run_id = self.db_service.save_screening_bundle(
                operation_id=op_id,
                jd_raw_text=jd_text,
                job_desc=workflow_final_state.get("job_description"),
                candidate_records=candidate_records,
                reports=reports,
                total_resumes_processed=len(parsed_resumes),
                duplicates_skipped=duplicates_skipped,
                execution_duration_seconds=duration_wf,
                errors=errors,
                execution_logs=execution_logs,
            )
        except Exception as db_err:
            errors.setdefault("persistence", []).append(f"SQLite persistence warning: {str(db_err)}")
            execution_logs.append(f"[Persistence Warning] {str(db_err)}")

        return ScreeningServiceResult(
            reports=reports,
            total_resumes_processed=len(parsed_resumes),
            duplicates_skipped=duplicates_skipped,
            errors=errors,
            execution_logs=execution_logs,
            execution_duration_seconds=duration_wf,
            run_id=persisted_run_id,
            operation_id=op_id,
        )

