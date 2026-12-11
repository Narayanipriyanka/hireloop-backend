"""
Self-contained unit test runner using standard library `unittest`.
Runs directly without requiring external test runners like pytest.
"""
import unittest
from pydantic import ValidationError

from config.settings import settings
from schemas.candidate_schema import (
    CandidateProfile,
    ContactInfo,
    EducationItem,
    ExperienceItem,
    ProjectItem,
)
from schemas.job_schema import JobDescription, JobRequirement
from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    RequirementMatch,
    ResumeEvidence,
    ScoreBreakdown,
)


class TestSchemas(unittest.TestCase):
    def test_settings_initialization(self):
        """Verify settings loads default local parameters properly."""
        self.assertEqual(settings.llm_model, "llama3.2:1b")
        self.assertEqual(settings.embedding_model, "nomic-embed-text")
        self.assertTrue(settings.ollama_base_url.startswith("http"))
        self.assertGreater(settings.chunk_size, 0)
        self.assertGreaterEqual(settings.retrieval_top_k, 1)
        self.assertTrue(settings.chroma_db_dir.exists())

    def test_candidate_profile_schema(self):
        """Verify CandidateProfile handles valid data and defaults."""
        data = {
            "contact_info": {
                "full_name": "Jane Doe",
                "email": "jane@example.com",
                "location": "New York, USA",
            },
            "skills": ["Python", "FastAPI", "SQL"],
            "education": [
                {
                    "institution": "Tech University",
                    "degree": "B.S. in Computer Science",
                    "graduation_year": "2023",
                }
            ],
            "experience": [
                {
                    "title": "Software Engineer",
                    "company": "Tech Corp",
                    "duration": "2023 - Present",
                    "responsibilities": ["Building REST APIs", "Optimizing DB queries"],
                }
            ],
            "projects": [
                {
                    "name": "RAG Chatbot",
                    "description": "Local search assistant",
                    "technologies": ["LangChain", "ChromaDB"],
                }
            ],
            "certifications": ["AWS Certified Cloud Practitioner"],
        }

        profile = CandidateProfile(**data)
        self.assertEqual(profile.contact_info.full_name == "Jane Doe", True)
        self.assertEqual(len(profile.skills), 3)
        self.assertEqual(profile.education[0].graduation_year, "2023")
        self.assertEqual(len(profile.experience[0].responsibilities), 2)

    def test_job_description_schema(self):
        """Verify JobDescription parses mandatory and optional requirements."""
        jd_data = {
            "job_title": "AI/ML Engineer",
            "department": "Engineering",
            "experience_level": "Mid-Level",
            "mandatory_requirements": [
                {
                    "name": "Python",
                    "category": "Technical",
                    "is_mandatory": True,
                    "minimum_years": 2.0,
                },
                {
                    "name": "ChromaDB / Vector Search",
                    "category": "Technical",
                    "is_mandatory": True,
                },
            ],
            "optional_requirements": [
                {
                    "name": "Docker",
                    "category": "DevOps",
                    "is_mandatory": False,
                }
            ],
            "key_responsibilities": ["Design local RAG workflows", "Deploy models with Ollama"],
        }

        jd = JobDescription(**jd_data)
        self.assertEqual(jd.job_title, "AI/ML Engineer")
        self.assertEqual(len(jd.mandatory_requirements), 2)
        self.assertEqual(jd.mandatory_requirements[0].minimum_years, 2.0)
        self.assertEqual(len(jd.optional_requirements), 1)
        self.assertFalse(jd.optional_requirements[0].is_mandatory)

    def test_evaluation_schema_and_scores(self):
        """Verify CandidateEvaluationReport, score boundaries, and human-in-the-loop notice."""
        match1 = RequirementMatch(
            requirement_name="Python",
            is_mandatory=True,
            is_met=True,
            confidence_score=0.95,
            evidence=[
                ResumeEvidence(
                    quote="3+ years of Python programming",
                    source_file="resume_jane.pdf",
                    page_number=1,
                )
            ],
            comment="Strong match demonstrated in experience section.",
        )

        report = CandidateEvaluationReport(
            candidate_name="Jane Doe",
            job_title="AI/ML Engineer",
            scores=ScoreBreakdown(
                mandatory_score=100.0,
                optional_score=50.0,
                overall_match_score=85.0,
            ),
            matched_requirements=[match1],
            missing_requirements=["Docker"],
            unverified_requirements=[],
            strengths=["Demonstrated experience with Python and API design"],
            areas_for_review=["Assess familiarity with containerization during interview"],
            summary="Candidate meets all mandatory requirements with strong Python credentials.",
        )

        self.assertEqual(report.candidate_name, "Jane Doe")
        self.assertEqual(report.scores.overall_match_score, 85.0)
        self.assertEqual(report.matched_requirements[0].evidence[0].source_file, "resume_jane.pdf")
        self.assertIn("No autonomous hiring decisions", report.human_in_the_loop_notice)

    def test_job_description_placeholder_rejection(self):
        """Verify JobDescription and JobRequirement reject literal placeholder values like 'string'."""
        with self.assertRaises(ValidationError):
            JobDescription(job_title="string")

        with self.assertRaises(ValidationError):
            JobRequirement(name="string")

        with self.assertRaises(ValidationError):
            JobRequirement(name="skill name")

        # Valid names should succeed
        valid_req = JobRequirement(name="Java", is_mandatory=True)
        self.assertEqual(valid_req.name, "Java")
        valid_jd = JobDescription(job_title="Junior Java Developer")
        self.assertEqual(valid_jd.job_title, "Junior Java Developer")

    def test_score_validation_bounds(self):
        """Verify score limits (0.0 to 100.0) trigger validation error if exceeded."""
        with self.assertRaises(ValidationError):
            ScoreBreakdown(mandatory_score=120.0)

        with self.assertRaises(ValidationError):
            ScoreBreakdown(optional_score=-5.0)

        with self.assertRaises(ValidationError):
            RequirementMatch(
                requirement_name="Python",
                is_met=True,
                confidence_score=1.5,  # Exceeds max 1.0
            )


if __name__ == "__main__":
    unittest.main()
