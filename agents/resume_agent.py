from typing import Optional
from schemas.candidate_schema import CandidateProfile
from ingestion.resume_parser import ResumeDocument
from services.llm_service import LLMService
from utils.prompts import RESUME_EXTRACTION_SYSTEM, RESUME_EXTRACTION_USER

class ResumeExtractionAgent:
    """
    Agent 1: Extracts candidate qualifications from parsed resume documents.
    Responsibilities:
    - Extracts non-protected contact information, skills, education, experience, and projects.
    - Never infers age, gender, race, religion, marital status, or protected characteristics.
    - Flags absent fields as null or empty lists without hallucinating.
    - Returns structured Pydantic CandidateProfile.
    """

    def __init__(self, llm_service: Optional[LLMService] = None):
        self.llm = llm_service or LLMService()

    def extract(self, resume_doc: ResumeDocument) -> CandidateProfile:
        """Extract structured qualifications from a ResumeDocument."""
        raw_text = resume_doc.raw_text.strip()
        if not raw_text:
            return CandidateProfile(raw_summary="Empty or unreadable resume text.")

        prompt = RESUME_EXTRACTION_USER.format(resume_text=raw_text)
        
        profile = self.llm.generate_structured(
            prompt=prompt,
            response_model=CandidateProfile,
            system_instruction=RESUME_EXTRACTION_SYSTEM
        )
        return profile

