from typing import List, Optional
from pydantic import BaseModel, Field

class ContactInfo(BaseModel):
    """Candidate contact details (non-protected identifiers only)."""
    full_name: str = Field(default="", description="Candidate's full name")
    email: Optional[str] = Field(default=None, description="Contact email address")
    phone: Optional[str] = Field(default=None, description="Contact phone number")
    location: Optional[str] = Field(default=None, description="General city/country location")
    linkedin: Optional[str] = Field(default=None, description="LinkedIn profile URL or handle")
    github: Optional[str] = Field(default=None, description="GitHub profile URL or handle")

class EducationItem(BaseModel):
    """Candidate educational qualification."""
    institution: str = Field(default="", description="Name of university, college, or school")
    degree: str = Field(default="", description="Degree or diploma earned (e.g., B.S. in Computer Science)")
    graduation_year: Optional[str] = Field(default=None, description="Year of graduation or expected completion")

class ExperienceItem(BaseModel):
    """Work experience entry."""
    title: str = Field(default="", description="Job title or role")
    company: str = Field(default="", description="Company or organization name")
    duration: Optional[str] = Field(default=None, description="Duration or dates of employment (e.g., 2021-2023)")
    responsibilities: List[str] = Field(default_factory=list, description="Key duties and achievements")

class ProjectItem(BaseModel):
    """Notable project description."""
    name: str = Field(default="", description="Project title")
    description: Optional[str] = Field(default=None, description="Summary of project purpose and candidate's contribution")
    technologies: List[str] = Field(default_factory=list, description="Tools and technologies used")

class CandidateProfile(BaseModel):
    """
    Extracted candidate profile.
    Notice: Strictly excludes age, gender, race, religion, marital status,
    or other protected characteristics.
    """
    contact_info: ContactInfo = Field(default_factory=ContactInfo)
    skills: List[str] = Field(default_factory=list, description="List of technical and domain skills")
    education: List[EducationItem] = Field(default_factory=list, description="Educational background")
    experience: List[ExperienceItem] = Field(default_factory=list, description="Chronological work experience")
    projects: List[ProjectItem] = Field(default_factory=list, description="Key personal or professional projects")
    certifications: List[str] = Field(default_factory=list, description="Certifications or professional licenses")
    raw_summary: Optional[str] = Field(default=None, description="Brief non-protected summary from resume")

