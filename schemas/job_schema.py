from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

class JobRequirement(BaseModel):
    """Specific skill, experience, or credential criterion from the Job Description."""
    name: str = Field(description="Name or short description of the requirement (e.g., 'Python', 'FastAPI')")
    category: str = Field(default="Technical", description="Category: 'Technical', 'Experience', 'Education', or 'Soft Skill'")
    is_mandatory: bool = Field(default=True, description="True if requirement is required/mandatory, False if preferred/optional")
    minimum_years: Optional[float] = Field(default=None, description="Minimum years of experience required if specified")

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        clean = v.strip()
        if clean.lower() in {"string", "skill name", "null", "none", ""}:
            raise ValueError(f"Requirement name cannot be a placeholder: '{v}'")
        return clean

class JobDescription(BaseModel):
    """
    Structured breakdown of a job opening.
    Parsed from raw job description text by the Job Requirement Analysis Agent.
    """
    job_title: str = Field(description="Title of the position")
    department: Optional[str] = Field(default=None, description="Department or team name")
    experience_level: Optional[str] = Field(default=None, description="Target seniority (e.g., Junior, Mid, Senior, Lead)")
    mandatory_requirements: List[JobRequirement] = Field(
        default_factory=list,
        description="Must-have qualifications and skills"
    )
    optional_requirements: List[JobRequirement] = Field(
        default_factory=list,
        description="Nice-to-have or preferred qualifications"
    )
    key_responsibilities: List[str] = Field(
        default_factory=list,
        description="Primary role responsibilities"
    )

    @field_validator("job_title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        clean = v.strip()
        if clean.lower() in {"string", "position title from job description", "null", "none", ""}:
            raise ValueError(f"Job title cannot be a placeholder: '{v}'")
        return clean

