from typing import List, Optional
from pydantic import BaseModel, Field

from schemas.candidate_schema import CandidateProfile
from schemas.job_schema import JobDescription
from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    ScoreBreakdown,
    RequirementMatch,
)
from agents.matching_agent import MatchingResult
from services.llm_service import LLMService
from utils.prompts import EVALUATION_REVIEW_SYSTEM, EVALUATION_REVIEW_USER

class EvaluationSynthesisResponse(BaseModel):
    """Internal model for LLM synthesis of strengths and interview areas."""
    strengths: List[str] = Field(default_factory=list)
    areas_for_review: List[str] = Field(default_factory=list)
    summary: str = Field(default="")

class EvaluationReviewAgent:
    """
    Agent 4: Synthesizes match results into transparent, objective candidate reports.
    Responsibilities:
    - Calculates transparent mathematical score breakdown without division-by-zero.
    - Weights: Mandatory requirements (70%), Optional requirements (30%).
    - Generates targeted interview probe questions for missing/unverified items.
    - Strictly avoids autonomous hiring/rejection decisions.
    - Enforces ethical governance and human-in-the-loop review notices.
    """

    MANDATORY_WEIGHT = 0.70
    OPTIONAL_WEIGHT = 0.30

    def __init__(self, llm_service: Optional[LLMService] = None):
        self.llm = llm_service or LLMService()

    def calculate_scores(
        self,
        job_desc: JobDescription,
        matching_result: MatchingResult
    ) -> ScoreBreakdown:
        """
        Calculates transparent scoring breakdown based on verified evidence.
        - Matched: 1.0 credit
        - Partially Matched: 0.5 credit
        - Missing / Unverified: 0.0 credit
        Guards safely against division-by-zero if no requirements are specified.
        Base denominators are strictly determined by job_desc requirements when available.
        """
        all_evals = (
            matching_result.matched_requirements +
            matching_result.partially_matched_requirements +
            matching_result.missing_requirements +
            matching_result.unverified_requirements
        )

        mandatory_items = [r for r in all_evals if r.is_mandatory]
        optional_items = [r for r in all_evals if not r.is_mandatory]

        # Use job_desc counts as canonical denominators if provided, else evaluated counts
        total_mandatory_count = len(job_desc.mandatory_requirements) if job_desc.mandatory_requirements else len(mandatory_items)
        total_optional_count = len(job_desc.optional_requirements) if job_desc.optional_requirements else len(optional_items)

        def compute_group_score(items: List[RequirementMatch], total_count: int) -> float:
            if total_count <= 0:
                return 0.0
            total_points = 0.0
            for item in items:
                if item in matching_result.matched_requirements:
                    total_points += 1.0
                elif item in matching_result.partially_matched_requirements:
                    total_points += 0.5
            return round((total_points / total_count) * 100.0, 2)

        m_score = compute_group_score(mandatory_items, total_mandatory_count)
        o_score = compute_group_score(optional_items, total_optional_count)

        # Weighted calculation
        if total_mandatory_count > 0 and total_optional_count > 0:
            overall = round((m_score * self.MANDATORY_WEIGHT) + (o_score * self.OPTIONAL_WEIGHT), 2)
        elif total_mandatory_count > 0:
            overall = m_score
        elif total_optional_count > 0:
            overall = o_score
        else:
            overall = 0.0

        return ScoreBreakdown(
            mandatory_score=m_score,
            optional_score=o_score,
            overall_match_score=overall
        )

    def evaluate(
        self,
        candidate_id: str,
        profile: CandidateProfile,
        job_desc: JobDescription,
        matching_result: MatchingResult,
        source_filename: Optional[str] = None
    ) -> CandidateEvaluationReport:
        """
        Produces the final objective CandidateEvaluationReport.
        Combines mathematical scoring with LLM-synthesized interview probes.
        """
        scores = self.calculate_scores(job_desc, matching_result)

        candidate_name = profile.contact_info.full_name or candidate_id
        matched_count = len(matching_result.matched_requirements) + len(matching_result.partially_matched_requirements)
        missing_count = len(matching_result.missing_requirements)
        unverified_count = len(matching_result.unverified_requirements)

        # Build summary of criteria for synthesis
        details_lines = []
        for r in matching_result.matched_requirements:
            details_lines.append(f"- MATCHED: {r.requirement_name} ({r.comment or 'Verified with evidence'})")
        for r in matching_result.partially_matched_requirements:
            details_lines.append(f"- PARTIAL: {r.requirement_name} ({r.comment or 'Moderate confidence'})")
        for r in matching_result.missing_requirements:
            details_lines.append(f"- MISSING: {r.requirement_name} (No evidence found)")
        for r in matching_result.unverified_requirements:
            details_lines.append(f"- UNVERIFIED: {r.requirement_name} ({r.comment or 'Needs verification'})")

        details_str = "\n".join(details_lines) if details_lines else "No specific requirement evaluations available."

        prompt = EVALUATION_REVIEW_USER.format(
            candidate_name=candidate_name,
            job_title=job_desc.job_title,
            matched_count=matched_count,
            missing_count=missing_count,
            unverified_count=unverified_count,
            matching_details=details_str
        )

        try:
            synthesis = self.llm.generate_structured(
                prompt=prompt,
                response_model=EvaluationSynthesisResponse,
                system_instruction=EVALUATION_REVIEW_SYSTEM
            )
            strengths = synthesis.strengths
            areas_for_review = synthesis.areas_for_review
            summary_text = synthesis.summary
        except Exception:
            # Deterministic fallback if LLM synthesis fails
            strengths = [r.requirement_name for r in matching_result.matched_requirements]
            areas_for_review = [f"Probe candidate experience regarding: {r.requirement_name}" for r in matching_result.missing_requirements]
            summary_text = f"Automated evaluation completed for {candidate_name}. Overall match score: {scores.overall_match_score}%."

        # Flatten missing and unverified names for clean reporting
        missing_names = [r.requirement_name for r in matching_result.missing_requirements]
        unverified_names = [r.requirement_name for r in matching_result.unverified_requirements]

        return CandidateEvaluationReport(
            candidate_id=candidate_id,
            source_filename=source_filename,
            candidate_name=candidate_name,
            job_title=job_desc.job_title,
            scores=scores,
            matched_requirements=matching_result.matched_requirements,
            partially_matched_requirements=matching_result.partially_matched_requirements,
            missing_requirements=missing_names,
            unverified_requirements=unverified_names,
            strengths=strengths,
            areas_for_review=areas_for_review,
            summary=summary_text
        )

