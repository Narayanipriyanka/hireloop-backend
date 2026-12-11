"""
Agent 3: CandidateComparisonAgent
Reuses CandidateComparisonService without duplicating comparison logic
or recalculating screening scores.
"""
from typing import Any, Dict, List, Optional

from services.ops import CandidateComparisonService


class CandidateComparisonAgent:
    def __init__(self, comparison_service: CandidateComparisonService):
        self.comparison_svc = comparison_service

    def compare(
        self,
        job_id: Optional[str],
        candidate_ids: Optional[List[str]] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not job_id:
            return {"error": "No job_id available to compare candidates.", "candidates": []}
        return self.comparison_svc.compare_candidates_for_job(
            job_id=job_id,
            candidate_ids=candidate_ids or None,
            run_id=run_id,
        )

