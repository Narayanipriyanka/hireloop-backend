from typing import List, Dict, Any, Optional, TypedDict
from schemas.candidate_schema import CandidateProfile
from schemas.job_schema import JobDescription
from schemas.evaluation_schema import CandidateEvaluationReport
from ingestion.resume_parser import ResumeDocument
from agents.matching_agent import MatchingResult

class ScreeningState(TypedDict):
    """
    Typed shared state for the LangGraph Screening Workflow.
    Maintains clean state transitions, per-candidate isolation, and execution logs.
    """
    # Inputs
    job_description_text: str
    resume_documents: List[ResumeDocument]

    # Global Job Analysis
    job_description: Optional[JobDescription]

    # Candidate Iteration Control
    current_candidate_index: int
    current_candidate_id: Optional[str]

    # Intermediate Candidate Results (keyed by candidate_id)
    candidate_profiles: Dict[str, CandidateProfile]
    matching_results: Dict[str, MatchingResult]

    # Final Output Reports (list of final decision-support evaluation reports)
    evaluation_reports: List[CandidateEvaluationReport]

    # Execution Observability
    processing_status: str  # e.g., 'INITIALIZED', 'ANALYZING_JD', 'PROCESSING_CANDIDATE', 'COMPLETED', 'FAILED'
    errors: Dict[str, List[str]]  # candidate_id -> list of error messages, or 'global' -> errors
    execution_logs: List[str]  # Ordered operational logs

