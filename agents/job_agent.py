from typing import Optional
from schemas.job_schema import JobDescription
from services.llm_service import LLMService
from utils.prompts import JOB_ANALYSIS_SYSTEM, JOB_ANALYSIS_USER

class JobRequirementAgent:
    """
    Agent 2: Analyzes job descriptions to extract structured criteria.
    Responsibilities:
    - Identifies job title, department, and experience level.
    - Classifies requirements into mandatory (must-have) vs optional (nice-to-have).
    - Preserves explicit experience thresholds.
    - Returns structured Pydantic JobDescription.
    - Does not invent requirements or promote optional requirements to mandatory.
    """

    def __init__(self, llm_service: Optional[LLMService] = None):
        self.llm = llm_service or LLMService()

    def analyze(self, job_description_text: str) -> JobDescription:
        """Extract structured criteria from raw Job Description text."""
        clean_text = job_description_text.strip()
        if not clean_text:
            return JobDescription(job_title="Unknown Role")

        prompt = JOB_ANALYSIS_USER.format(job_description_text=clean_text)

        jd = self.llm.generate_structured(
            prompt=prompt,
            response_model=JobDescription,
            system_instruction=JOB_ANALYSIS_SYSTEM
        )

        # Post-validation: ensure job_title and requirements are not placeholders
        if jd.job_title.lower() in {"string", "position title from job description", "null", "none", ""}:
            raise ValueError(f"JobRequirementAgent extracted invalid placeholder job title: '{jd.job_title}'")

        # Filter out any placeholder requirements that may have bypassed validation
        valid_mandatory = [
            r for r in jd.mandatory_requirements
            if r.name.lower() not in {"string", "skill name", "null", "none", ""}
        ]
        valid_optional = [
            r for r in jd.optional_requirements
            if r.name.lower() not in {"string", "skill name", "null", "none", ""}
        ]

        if not valid_mandatory and not valid_optional:
            raise ValueError("JobRequirementAgent failed to extract any valid mandatory or optional requirements.")

        # Ensure is_mandatory flags strictly align with the list they belong to
        for r in valid_mandatory:
            r.is_mandatory = True
        for r in valid_optional:
            r.is_mandatory = False

        jd.mandatory_requirements = valid_mandatory
        jd.optional_requirements = valid_optional

        return jd

