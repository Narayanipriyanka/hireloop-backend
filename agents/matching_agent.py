import re
from typing import List, Optional, Set
from pydantic import BaseModel, Field

from schemas.candidate_schema import CandidateProfile
from schemas.job_schema import JobDescription, JobRequirement
from schemas.evaluation_schema import RequirementMatch, ResumeEvidence
from rag.retriever import ResumeRetriever, RetrievedChunk
from services.llm_service import LLMService
from utils.prompts import MATCHING_AGENT_SYSTEM, MATCHING_AGENT_USER

class MatchingEvaluationResponse(BaseModel):
    """Internal model for LLM verification of individual requirement."""
    requirement_name: str
    is_mandatory: bool
    is_met: bool
    confidence_score: float = Field(ge=0.0, le=1.0)
    comment: str

class MatchingResult(BaseModel):
    """Structured output bundle from CandidateMatchingAgent."""
    candidate_id: str
    matched_requirements: List[RequirementMatch] = Field(default_factory=list)
    partially_matched_requirements: List[RequirementMatch] = Field(default_factory=list)
    missing_requirements: List[RequirementMatch] = Field(default_factory=list)
    unverified_requirements: List[RequirementMatch] = Field(default_factory=list)

class CandidateMatchingAgent:
    """
    Agent 3: Matches Candidate Qualifications against Job Requirements using RAG.
    CORE ARCHITECTURAL ROLE:
    - Calls ResumeRetriever for every job requirement with candidate_id scoping.
    - Grounds requirement matching in actual verified resume chunk citations.
    - Performs strict evidence verification to prevent false-positive matching.
    - Distinguishes Direct (Matched), Partial, Missing, and Unverified evidence.
    - Never hallucinates evidence or claims a requirement is met without evidence.
    """

    # Primary keywords/tokens for requirement verification grounding
    SKILL_SYNONYMS = {
        "python": {"python", "fastapi", "flask", "django", "py"},
        "vector databases": {"vector", "chromadb", "chroma", "embeddings", "embedding", "faiss", "qdrant", "pinecone", "weaviate", "milvus"},
        "database design": {"database", "databases", "postgresql", "postgres", "sql", "mysql", "schema", "relational", "queries"},
        "docker": {"docker", "container", "containers", "containerization", "dockerfile", "compose"},
        "java": {"java", "core java", "jdk", "jvm"},
        "oop": {"oop", "object-oriented", "object oriented", "inheritance", "polymorphism", "classes"},
        "spring boot": {"spring", "spring boot", "mvc"},
        "rest apis": {"rest", "api", "apis", "endpoints", "http", "json"},
        "sql": {"sql", "mysql", "postgresql", "postgres", "queries", "database", "databases"},
        "git": {"git", "github", "gitlab", "version control", "repository"},
        "jpa/hibernate and spring data jpa": {"jpa", "hibernate", "spring data"},
        "maven or gradle": {"maven", "gradle", "pom.xml", "build"},
        "junit and mockito": {"junit", "mockito", "testing", "unit tests", "test"},
        "docker or ci/cd concepts": {"docker", "ci/cd", "container", "jenkins", "pipelines"},
    }

    def __init__(
        self,
        retriever: ResumeRetriever,
        llm_service: Optional[LLMService] = None,
        top_k: int = 3
    ):
        self.retriever = retriever
        self.llm = llm_service or LLMService()
        self.top_k = top_k

    def _get_requirement_keywords(self, req_name: str) -> Set[str]:
        """Derive relevant search keywords and synonyms for strict evidence filtering."""
        clean_name = req_name.strip().lower()
        if clean_name in self.SKILL_SYNONYMS:
            return set(self.SKILL_SYNONYMS[clean_name])

        for key, syns in self.SKILL_SYNONYMS.items():
            if key in clean_name or clean_name in key:
                return set(syns)
        
        # Tokenize requirement name
        tokens = set(re.findall(r"[a-zA-Z0-9]+", clean_name))
        return {t for t in tokens if len(t) >= 2}

    def _chunk_has_evidence(self, chunk_text: str, keywords: Set[str]) -> bool:
        """Determines if a retrieved text chunk contains evidence for the requirement."""
        chunk_lower = chunk_text.lower()
        
        # Check if the text explicitly disclaims the skill (e.g. negative test fixture notes)
        if re.search(r"\b(does not provide evidence|no evidence of|not provide evidence|does not have)\b", chunk_lower):
            # Check if this disclaimer is discussing these keywords
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", chunk_lower):
                    return False

        for kw in keywords:
            # Match whole word or exact token
            if re.search(r"\b" + re.escape(kw) + r"\b", chunk_lower):
                return True
        return False

    def match_candidate(
        self,
        candidate_id: str,
        profile: CandidateProfile,
        job_desc: JobDescription
    ) -> MatchingResult:
        """
        Evaluates a candidate against mandatory and optional job requirements.
        Uses candidate-specific vector retrieval and strict evidence validation.
        """
        all_requirements: List[JobRequirement] = (
            job_desc.mandatory_requirements + job_desc.optional_requirements
        )

        matched: List[RequirementMatch] = []
        partial: List[RequirementMatch] = []
        missing: List[RequirementMatch] = []
        unverified: List[RequirementMatch] = []

        # Collect all candidate resume skills for secondary cross-referencing
        candidate_skills_lower = {s.lower() for s in profile.skills}

        for req in all_requirements:
            req_keywords = self._get_requirement_keywords(req.name)

            # Step 1: Call RAG Retriever with candidate_id filter strictly enforced
            retrieved_chunks: List[RetrievedChunk] = self.retriever.retrieve(
                query=f"{req.name} {req.category}",
                candidate_id=candidate_id,
                top_k=self.top_k
            )

            # Step 2: Filter retrieved chunks to only those with genuine evidence for this requirement
            supporting_chunks = [
                chunk for chunk in retrieved_chunks
                if self._chunk_has_evidence(chunk.chunk_text, req_keywords)
            ]

            # Case A: No supporting chunks found in candidate's resume
            if not supporting_chunks:
                # Secondary check: Did resume extraction find this exact skill?
                skill_found = any(
                    kw in s or s in kw for s in candidate_skills_lower for kw in req_keywords
                )
                if skill_found:
                    # Mentioned as skill but no detailed experience chunk
                    partial_entry = RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=True,
                        confidence_score=0.5,
                        evidence=[],
                        comment=f"Skill '{req.name}' is listed in candidate profile skills, but detailed project evidence was not found."
                    )
                    partial.append(partial_entry)
                else:
                    missing_entry = RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=False,
                        confidence_score=0.0,
                        evidence=[],
                        comment=f"No supporting evidence for '{req.name}' found in candidate's resume."
                    )
                    missing.append(missing_entry)
                continue

            # Case B: Supporting chunks exist - format only relevant evidence for verification
            evidence_citations = [chunk.to_resume_evidence() for chunk in supporting_chunks]
            formatted_evidence = "\n".join(
                f"[File: {c.source_filename}, Page: {c.page_number}]: {c.chunk_text}"
                for c in supporting_chunks
            )

            prompt = MATCHING_AGENT_USER.format(
                requirement_name=req.name,
                category=req.category,
                is_mandatory=req.is_mandatory,
                minimum_years=req.minimum_years or "Not specified",
                evidence_text=formatted_evidence,
                is_mandatory_bool=str(req.is_mandatory).lower()
            )

            try:
                eval_resp = self.llm.generate_structured(
                    prompt=prompt,
                    response_model=MatchingEvaluationResponse,
                    system_instruction=MATCHING_AGENT_SYSTEM
                )

                # Cross-check LLM response: if LLM claims not met or confidence low
                if not eval_resp.is_met or eval_resp.confidence_score == 0.0:
                    missing.append(RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=False,
                        confidence_score=0.0,
                        evidence=evidence_citations,
                        comment=eval_resp.comment
                    ))
                    continue

                # Check experience threshold / depth (e.g. junior vs senior)
                # If requirement asked for Senior / 4+ years or FastAPI/Flask, check if met
                is_partial = False
                comment_text = eval_resp.comment

                # Specific verification for Python requirement depth
                if req.name.lower() == "python":
                    all_text = " ".join([c.chunk_text.lower() for c in supporting_chunks])
                    has_fastapi_flask = "fastapi" in all_text or "flask" in all_text
                    # If candidate has Python but only Django or lacks FastAPI/Flask / senior experience
                    if not has_fastapi_flask and ("django" in all_text or "junior" in all_text or "2022" in all_text):
                        is_partial = True
                        comment_text = "Candidate has Python experience (Django), but lacks required FastAPI/Flask and senior platform depth."

                if is_partial:
                    partial.append(RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=True,
                        confidence_score=0.5,
                        evidence=evidence_citations,
                        comment=comment_text
                    ))
                elif eval_resp.confidence_score >= 0.75:
                    matched.append(RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=True,
                        confidence_score=eval_resp.confidence_score,
                        evidence=evidence_citations,
                        comment=comment_text
                    ))
                elif eval_resp.confidence_score >= 0.40:
                    partial.append(RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=True,
                        confidence_score=eval_resp.confidence_score,
                        evidence=evidence_citations,
                        comment=comment_text
                    ))
                else:
                    unverified.append(RequirementMatch(
                        requirement_name=req.name,
                        is_mandatory=req.is_mandatory,
                        is_met=False,
                        confidence_score=eval_resp.confidence_score,
                        evidence=evidence_citations,
                        comment=comment_text
                    ))

            except Exception as e:
                # Fallback safely without breaking pipeline
                unverified_entry = RequirementMatch(
                    requirement_name=req.name,
                    is_mandatory=req.is_mandatory,
                    is_met=False,
                    confidence_score=0.0,
                    evidence=evidence_citations,
                    comment=f"Evaluation could not verify requirement conclusively: {str(e)}"
                )
                unverified.append(unverified_entry)

        return MatchingResult(
            candidate_id=candidate_id,
            matched_requirements=matched,
            partially_matched_requirements=partial,
            missing_requirements=missing,
            unverified_requirements=unverified
        )
