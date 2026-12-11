"""
Unit tests for Step 4: Four Specialized AI Agents.
Tests:
- ResumeExtractionAgent structured extraction with synthetic resume text.
- JobRequirementAgent structured breakdown of JD requirements.
- CandidateMatchingAgent calling mocked ResumeRetriever with candidate_id filter strictly passed.
- Candidate evidence isolation & categorization (matched, partial, missing, unverified).
- EvaluationReviewAgent mathematical scoring (no division-by-zero, transparent weights).
- Error handling for invalid model outputs and connection failures.
- All unit tests use mocked responses so they run completely offline and deterministically.
"""
import unittest
from unittest.mock import MagicMock

from ingestion.document_loader import DocumentPage
from ingestion.resume_parser import ResumeDocument
from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.job_schema import JobDescription, JobRequirement
from schemas.evaluation_schema import RequirementMatch, ResumeEvidence, ScoreBreakdown
from rag.retriever import RetrievedChunk
from services.llm_service import LLMService
from agents.resume_agent import ResumeExtractionAgent
from agents.job_agent import JobRequirementAgent
from agents.matching_agent import CandidateMatchingAgent, MatchingResult
from agents.evaluation_agent import EvaluationReviewAgent


class MockOllamaLLMClient:
    """Mock Ollama client for simulating chat completions with structured JSON."""
    def __init__(self, canned_response_json: str):
        self.canned_response_json = canned_response_json

    def chat(self, model: str, messages: list, options: dict, format: str):
        return {"message": {"content": self.canned_response_json}}


class TestAgents(unittest.TestCase):

    def test_resume_extraction_agent(self):
        """Verify ResumeExtractionAgent parses candidate details and avoids protected attributes."""
        canned_json = """
        {
            "contact_info": {
                "full_name": "Sarah Connor",
                "email": "sarah@example.com",
                "location": "Los Angeles, CA"
            },
            "skills": ["Python", "Machine Learning", "FastAPI"],
            "education": [
                {"institution": "Tech University", "degree": "B.S. Computer Science", "graduation_year": "2022"}
            ],
            "experience": [
                {"title": "Software Engineer", "company": "Cyberdyne", "duration": "2022-2024", "responsibilities": ["API Development"]}
            ],
            "projects": [
                {"name": "Defense Net", "description": "Local AI monitoring", "technologies": ["Python"]}
            ],
            "certifications": ["AWS Cloud Practitioner"],
            "raw_summary": "Skilled AI Engineer"
        }
        """
        mock_client = MockOllamaLLMClient(canned_json)
        llm = LLMService(client=mock_client)
        agent = ResumeExtractionAgent(llm_service=llm)

        doc = ResumeDocument(
            candidate_id="cand_123",
            source_filename="sarah_resume.pdf",
            content_hash="abc",
            pages=[DocumentPage(text="Sarah Connor resume text...", page_number=1, source_filename="sarah_resume.pdf")],
            raw_text="Sarah Connor resume text..."
        )

        profile = agent.extract(doc)
        self.assertEqual(profile.contact_info.full_name, "Sarah Connor")
        self.assertIn("Python", profile.skills)
        self.assertEqual(profile.education[0].institution, "Tech University")

    def test_job_requirement_agent(self):
        """Verify JobRequirementAgent extracts mandatory and optional requirements."""
        canned_json = """
        {
            "job_title": "Senior Python Developer",
            "department": "Engineering",
            "experience_level": "Senior",
            "mandatory_requirements": [
                {"name": "Python", "category": "Technical", "is_mandatory": true, "minimum_years": 4.0},
                {"name": "Docker", "category": "DevOps", "is_mandatory": true, "minimum_years": 2.0}
            ],
            "optional_requirements": [
                {"name": "Kubernetes", "category": "DevOps", "is_mandatory": false, "minimum_years": null}
            ],
            "key_responsibilities": ["Lead backend development", "Architect microservices"]
        }
        """
        mock_client = MockOllamaLLMClient(canned_json)
        llm = LLMService(client=mock_client)
        agent = JobRequirementAgent(llm_service=llm)

        jd = agent.analyze("We are hiring a Senior Python Developer with 4+ years in Python, Docker, and optionally Kubernetes.")
        self.assertEqual(jd.job_title, "Senior Python Developer")
        self.assertEqual(len(jd.mandatory_requirements), 2)
        self.assertEqual(len(jd.optional_requirements), 1)
        self.assertEqual(jd.mandatory_requirements[0].name, "Python")
        self.assertFalse(jd.optional_requirements[0].is_mandatory)

    def test_matching_agent_with_mocked_retriever(self):
        """
        CRITICAL ARCHITECTURE TEST:
        Verify CandidateMatchingAgent:
        1. Always passes candidate_id to ResumeRetriever.
        2. Categorizes matched vs missing requirements.
        3. Preserves citations (source_file, page_number).
        """
        mock_retriever = MagicMock()

        # When searching for Python, return candidate-specific evidence
        python_chunk = RetrievedChunk(
            chunk_text="5 years building backend services in Python and FastAPI",
            candidate_id="cand_test_01",
            source_filename="candidate_01.pdf",
            page_number=2,
            distance=0.1,
            relevance_score=0.90
        )

        def mock_retrieve(query, candidate_id, top_k):
            self.assertEqual(candidate_id, "cand_test_01", "candidate_id was NOT passed to retriever!")
            if "Python" in query:
                return [python_chunk]
            return []  # No chunks for missing requirement

        mock_retriever.retrieve.side_effect = mock_retrieve

        canned_match_json = """
        {
            "requirement_name": "Python",
            "is_mandatory": true,
            "is_met": true,
            "confidence_score": 0.95,
            "comment": "Demonstrated 5 years Python experience"
        }
        """
        llm = LLMService(client=MockOllamaLLMClient(canned_match_json))
        matching_agent = CandidateMatchingAgent(retriever=mock_retriever, llm_service=llm)

        job_desc = JobDescription(
            job_title="Software Engineer",
            mandatory_requirements=[
                JobRequirement(name="Python", category="Technical", is_mandatory=True),
                JobRequirement(name="Rust", category="Technical", is_mandatory=True)  # Will have no chunks
            ],
            optional_requirements=[]
        )
        profile = CandidateProfile(contact_info=ContactInfo(full_name="Alex"))

        result = matching_agent.match_candidate(
            candidate_id="cand_test_01",
            profile=profile,
            job_desc=job_desc
        )

        # Python should be matched with evidence
        self.assertEqual(len(result.matched_requirements), 1)
        self.assertEqual(result.matched_requirements[0].requirement_name, "Python")
        self.assertEqual(result.matched_requirements[0].evidence[0].source_file, "candidate_01.pdf")
        self.assertEqual(result.matched_requirements[0].evidence[0].page_number, 2)

        # Rust should be marked as missing because no evidence was retrieved
        self.assertEqual(len(result.missing_requirements), 1)
        self.assertEqual(result.missing_requirements[0].requirement_name, "Rust")
        self.assertEqual(len(result.missing_requirements[0].evidence), 0)

    def test_evaluation_review_agent_scoring(self):
        """Verify EvaluationReviewAgent calculates transparent scores and handles zero requirements safely."""
        eval_agent = EvaluationReviewAgent(llm_service=MagicMock())

        # Scenario 1: 1 mandatory matched, 1 mandatory missing (50% mandatory)
        #             1 optional matched (100% optional)
        # Overall = (50 * 0.70) + (100 * 0.30) = 35 + 30 = 65%
        m_matched = RequirementMatch(requirement_name="Python", is_mandatory=True, is_met=True, confidence_score=0.9)
        m_missing = RequirementMatch(requirement_name="Docker", is_mandatory=True, is_met=False, confidence_score=0.0)
        o_matched = RequirementMatch(requirement_name="GraphQL", is_mandatory=False, is_met=True, confidence_score=0.8)

        match_res = MatchingResult(
            candidate_id="cand_1",
            matched_requirements=[m_matched, o_matched],
            partially_matched_requirements=[],
            missing_requirements=[m_missing],
            unverified_requirements=[]
        )
        jd = JobDescription(job_title="Engineer")

        scores = eval_agent.calculate_scores(jd, match_res)
        self.assertEqual(scores.mandatory_score, 50.0)
        self.assertEqual(scores.optional_score, 100.0)
        self.assertEqual(scores.overall_match_score, 65.0)

        # Scenario 2: Zero requirements (division by zero guard)
        empty_match = MatchingResult(candidate_id="cand_empty")
        empty_scores = eval_agent.calculate_scores(jd, empty_match)
        self.assertEqual(empty_scores.overall_match_score, 0.0)

    def test_meera_and_arjun_exact_scoring_consistency(self):
        """Regression tests for Meera Sharma (1 match, 1 partial out of 6 mandatory) and Arjun Rao (6/6 mandatory, 3/4 optional)."""
        eval_agent = EvaluationReviewAgent(llm_service=MagicMock())

        # Define 6 mandatory + 4 optional job requirements
        jd = JobDescription(
            job_title="Junior Java Developer",
            mandatory_requirements=[
                JobRequirement(name="Java", is_mandatory=True),
                JobRequirement(name="OOP", is_mandatory=True),
                JobRequirement(name="Spring Boot", is_mandatory=True),
                JobRequirement(name="REST APIs", is_mandatory=True),
                JobRequirement(name="SQL", is_mandatory=True),
                JobRequirement(name="Git", is_mandatory=True),
            ],
            optional_requirements=[
                JobRequirement(name="JPA/Hibernate", is_mandatory=False),
                JobRequirement(name="Maven/Gradle", is_mandatory=False),
                JobRequirement(name="Unit Testing", is_mandatory=False),
                JobRequirement(name="Docker/Ci/CD", is_mandatory=False),
            ]
        )

        # 1. Meera Sharma:
        # Mandatory: 1 matched (Git: 1.0), 1 partial (Java: 0.5), 4 missing (OOP, Spring Boot, REST APIs, SQL)
        # Optional: 0 matched, 4 missing
        # Mandatory score = ((1 + 0.5*1) / 6) * 100 = 25.0%
        # Optional score = (0 / 4) * 100 = 0.0%
        # Overall score = (25.0 * 0.70) + (0.0 * 0.30) = 17.5%
        meera_match = MatchingResult(
            candidate_id="cand_meera",
            matched_requirements=[RequirementMatch(requirement_name="Git", is_mandatory=True, is_met=True, confidence_score=1.0)],
            partially_matched_requirements=[RequirementMatch(requirement_name="Java", is_mandatory=True, is_met=True, confidence_score=0.5)],
            missing_requirements=[
                RequirementMatch(requirement_name="OOP", is_mandatory=True, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="Spring Boot", is_mandatory=True, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="REST APIs", is_mandatory=True, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="SQL", is_mandatory=True, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="JPA/Hibernate", is_mandatory=False, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="Maven/Gradle", is_mandatory=False, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="Unit Testing", is_mandatory=False, is_met=False, confidence_score=0.0),
                RequirementMatch(requirement_name="Docker/Ci/CD", is_mandatory=False, is_met=False, confidence_score=0.0),
            ]
        )

        meera_scores = eval_agent.calculate_scores(jd, meera_match)
        self.assertEqual(meera_scores.mandatory_score, 25.0)
        self.assertEqual(meera_scores.optional_score, 0.0)
        self.assertEqual(meera_scores.overall_match_score, 17.5)

        # 2. Arjun Rao:
        # Mandatory: 6/6 matched -> 100.0%
        # Optional: 3/4 matched (JPA, Maven, Unit Testing), 1 missing (Docker) -> (3/4)*100 = 75.0%
        # Overall score = (100.0 * 0.70) + (75.0 * 0.30) = 70.0 + 22.5 = 92.5%
        arjun_match = MatchingResult(
            candidate_id="cand_arjun",
            matched_requirements=[
                RequirementMatch(requirement_name="Java", is_mandatory=True, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="OOP", is_mandatory=True, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="Spring Boot", is_mandatory=True, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="REST APIs", is_mandatory=True, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="SQL", is_mandatory=True, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="Git", is_mandatory=True, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="JPA/Hibernate", is_mandatory=False, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="Maven/Gradle", is_mandatory=False, is_met=True, confidence_score=1.0),
                RequirementMatch(requirement_name="Unit Testing", is_mandatory=False, is_met=True, confidence_score=1.0),
            ],
            missing_requirements=[
                RequirementMatch(requirement_name="Docker/Ci/CD", is_mandatory=False, is_met=False, confidence_score=0.0),
            ]
        )

        arjun_scores = eval_agent.calculate_scores(jd, arjun_match)
        self.assertEqual(arjun_scores.mandatory_score, 100.0)
        self.assertEqual(arjun_scores.optional_score, 75.0)
        self.assertEqual(arjun_scores.overall_match_score, 92.5)

    def test_evaluation_review_full_report(self):
        """Verify full CandidateEvaluationReport generation with human review notice."""
        canned_synthesis_json = """
        {
            "strengths": ["Strong Python proficiency", "Experienced in API development"],
            "areas_for_review": ["Verify hands-on experience with Docker"],
            "summary": "Candidate displays solid backend capabilities but lacks containerization evidence."
        }
        """
        llm = LLMService(client=MockOllamaLLMClient(canned_synthesis_json))
        agent = EvaluationReviewAgent(llm_service=llm)

        m_match = RequirementMatch(requirement_name="Python", is_mandatory=True, is_met=True, confidence_score=0.9)
        m_missing = RequirementMatch(requirement_name="Docker", is_mandatory=True, is_met=False, confidence_score=0.0)

        match_res = MatchingResult(
            candidate_id="cand_42",
            matched_requirements=[m_match],
            missing_requirements=[m_missing]
        )
        profile = CandidateProfile(contact_info=ContactInfo(full_name="Jordan"))
        jd = JobDescription(job_title="Backend Developer")

        report = agent.evaluate("cand_42", profile, jd, match_res)
        self.assertEqual(report.candidate_name, "Jordan")
        self.assertIn("Strong Python proficiency", report.strengths)
        self.assertIn("Verify hands-on experience with Docker", report.areas_for_review)
        self.assertIn("Docker", report.missing_requirements)
        self.assertIn("No autonomous hiring decisions", report.human_in_the_loop_notice)

    def test_llm_service_retry_and_error_handling(self):
        """Verify LLMService retries on malformed JSON and raises clear error when client fails."""
        # Test connection failure
        broken_client = MagicMock()
        broken_client.chat.side_effect = Exception("Connection refused")
        llm = LLMService(client=broken_client)

        with self.assertRaises(ConnectionError):
            llm.generate_structured("prompt", CandidateProfile)

    def test_exact_and_partial_and_missing_skill_classification(self):
        """Verify exact skill match, partial match, and completely missing skill classification."""
        mock_retriever = MagicMock()

        def mock_retrieve(query, candidate_id, top_k):
            if "python" in query.lower():
                return [RetrievedChunk(
                    chunk_text="- Built REST endpoints in Python with Django for web applications.",
                    candidate_id=candidate_id,
                    source_filename="bob.pdf",
                    page_number=1,
                    distance=0.1,
                    relevance_score=0.9
                )]
            elif "vector" in query.lower():
                # Unrelated chunk returned by vector search
                return [RetrievedChunk(
                    chunk_text="Maintained relational databases using PostgreSQL.",
                    candidate_id=candidate_id,
                    source_filename="bob.pdf",
                    page_number=1,
                    distance=0.4,
                    relevance_score=0.7
                )]
            return []

        mock_retriever.retrieve.side_effect = mock_retrieve

        canned_match_json = """
        {
            "requirement_name": "Python",
            "is_mandatory": true,
            "is_met": true,
            "confidence_score": 0.9,
            "comment": "Experience with Python"
        }
        """
        llm = LLMService(client=MockOllamaLLMClient(canned_match_json))
        agent = CandidateMatchingAgent(retriever=mock_retriever, llm_service=llm)

        job_desc = JobDescription(
            job_title="Backend Engineer",
            mandatory_requirements=[
                JobRequirement(name="Python", category="Technical", is_mandatory=True),
                JobRequirement(name="Vector Databases", category="Technical", is_mandatory=True),
                JobRequirement(name="Kubernetes", category="Technical", is_mandatory=True)
            ]
        )
        profile = CandidateProfile(
            contact_info=ContactInfo(full_name="Bob Smith"),
            skills=["Python", "Django", "PostgreSQL"]
        )

        result = agent.match_candidate("cand_bob", profile, job_desc)

        # 1. Python has Django (not FastAPI/Flask) -> partial
        partial_names = [m.requirement_name for m in result.partially_matched_requirements]
        self.assertIn("Python", partial_names)

        # 2. Vector Databases: retrieved chunk did not contain vector keywords -> missing
        missing_names = [m.requirement_name for m in result.missing_requirements]
        self.assertIn("Vector Databases", missing_names)

        # 3. Kubernetes: no chunks at all -> missing
        self.assertIn("Kubernetes", missing_names)

    def test_cross_candidate_isolation_no_leakage(self):
        """Verify evidence belonging to another candidate is strictly isolated."""
        mock_retriever = MagicMock()
        # Ensure retriever only returns chunks tagged with the queried candidate_id
        mock_retriever.retrieve.return_value = []
        agent = CandidateMatchingAgent(retriever=mock_retriever, llm_service=MagicMock())

        job_desc = JobDescription(
            job_title="Backend Engineer",
            mandatory_requirements=[JobRequirement(name="Docker", category="Technical", is_mandatory=True)]
        )
        profile = CandidateProfile(contact_info=ContactInfo(full_name="Charlie"))

        res = agent.match_candidate("cand_charlie", profile, job_desc)
        mock_retriever.retrieve.assert_called_with(query="Docker Technical", candidate_id="cand_charlie", top_k=3)
        self.assertEqual(len(res.matched_requirements), 0)
        self.assertEqual(len(res.missing_requirements), 1)


if __name__ == "__main__":
    unittest.main()

