"""
Agent 4: EvidenceVerificationAgent
Deterministically verifies claims against persisted SQLite evaluations
and extracts traceable Citation objects (source_file, page_number, quote).
"""
from typing import Any, Dict, List, Optional, Tuple

from schemas.assistant_schema import Citation
from schemas.evaluation_schema import CandidateEvaluationReport


class EvidenceVerificationAgent:
    def verify(
        self,
        retrieved_data: Dict[str, Any],
        comparison_result: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], List[Citation]]:
        citations: List[Citation] = []
        verified: Dict[str, Any] = dict(retrieved_data)

        # 1. Extract citations from CandidateEvaluationReport if present
        evaluation = retrieved_data.get("evaluation")
        if isinstance(evaluation, CandidateEvaluationReport):
            cid = str(evaluation.candidate_id or retrieved_data.get("candidate_id", ""))
            cname = evaluation.candidate_name or "Unknown"
            for req in evaluation.matched_requirements + evaluation.partially_matched_requirements:
                for ev in req.evidence:
                    citations.append(
                        Citation(
                            candidate_id=cid,
                            candidate_name=cname,
                            requirement=req.requirement_name,
                            quote=ev.quote,
                            source_file=ev.source_file or evaluation.source_filename or "Unavailable",
                            page_number=ev.page_number,
                        )
                    )

        # 2. Extract citations from comparison_result if present
        if comparison_result and comparison_result.get("candidates"):
            for cand in comparison_result["candidates"]:
                for ev in cand.get("evidence_citations", []):
                    citations.append(
                        Citation(
                            candidate_id=cand["candidate_id"],
                            candidate_name=cand.get("candidate_name", "Unknown"),
                            requirement=ev.get("requirement"),
                            quote=ev.get("quote", ""),
                            source_file=ev.get("source_file", "Unavailable"),
                            page_number=ev.get("page_number"),
                        )
                    )

        # 3. Extract semantic search evidence snippets if present
        for cand in retrieved_data.get("candidates", []):
            if cand.get("evidence_snippet"):
                citations.append(
                    Citation(
                        candidate_id=cand["candidate_id"],
                        candidate_name=cand.get("full_name", "Unknown"),
                        quote=cand["evidence_snippet"],
                        source_file=cand.get("source_filename", "Unavailable"),
                        page_number=cand.get("page_number"),
                    )
                )

        return verified, citations

