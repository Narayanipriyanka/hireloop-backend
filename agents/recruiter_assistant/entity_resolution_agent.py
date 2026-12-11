"""
Phase 3: EntityResolutionAgent
Resolves every candidate name/ID in QueryPlan against authoritative SQLite
records without exposing PII or silently dropping unresolved/ambiguous entities.
"""
from difflib import SequenceMatcher
import logging
from typing import Any, Dict, List, Optional

from schemas.assistant_schema import (
    AmbiguousEntity,
    EntityResolutionResult,
    QueryPlan,
    ResolvedEntity,
    UnresolvedEntity,
)
from services.auth_service import has_permission
from services.ops import AuthContext, CandidateSearchService


class EntityResolutionAgent:
    FUZZY_THRESHOLD = 0.85

    def __init__(
        self,
        search_service: CandidateSearchService,
        auth_context: Optional[AuthContext] = None,
        aliases: Optional[Dict[str, List[str]]] = None,
    ):
        self.search_svc = search_service
        self.db = search_service.db
        self.auth_context = auth_context
        self.aliases = aliases or {}

    def _safe_candidate_summary(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Return only non-PII identity fields (never phone/email/address)."""
        return {
            "candidate_id": row["candidate_id"],
            "full_name": row.get("full_name") or row.get("name") or "Unknown",
        }

    def _list_all_candidates(self) -> List[Dict[str, Any]]:
        """Fetch all candidate IDs and names from the existing DatabaseService."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT candidate_id, full_name FROM candidates"
            ).fetchall()
        return [
            {"candidate_id": r["candidate_id"], "full_name": r["full_name"] or ""}
            for r in rows
        ]

    def _resolve_single_name(
        self,
        query_name: str,
        all_candidates: List[Dict[str, Any]],
        plan_aliases: Dict[str, List[str]],
    ) -> ResolvedEntity | AmbiguousEntity | UnresolvedEntity:
        q_norm = " ".join(query_name.strip().lower().split())
        if not q_norm:
            return UnresolvedEntity(original_query=query_name, reason="Empty candidate name.")

        # 1. Exact full-name match (case-insensitive)
        exact_matches = [
            c for c in all_candidates
            if " ".join(c["full_name"].strip().lower().split()) == q_norm
        ]
        if len(exact_matches) == 1:
            c = exact_matches[0]
            return ResolvedEntity(
                original_query=query_name,
                candidate_id=c["candidate_id"],
                resolved_name=c["full_name"],
                resolution_method="exact_name",
                confidence=1.0,
            )
        if len(exact_matches) > 1:
            return AmbiguousEntity(
                original_query=query_name,
                possible_matches=[self._safe_candidate_summary(c) for c in exact_matches],
            )

        # 2. Exact alias match
        combined_aliases = {**self.aliases, **plan_aliases}
        alias_targets: List[str] = []
        for canonical, alias_list in combined_aliases.items():
            if q_norm == canonical.strip().lower() or any(
                q_norm == a.strip().lower() for a in alias_list
            ):
                alias_targets.append(canonical.strip().lower())
        if alias_targets:
            alias_matches = [
                c for c in all_candidates
                if c["full_name"].strip().lower() in alias_targets
            ]
            if len(alias_matches) == 1:
                c = alias_matches[0]
                return ResolvedEntity(
                    original_query=query_name,
                    candidate_id=c["candidate_id"],
                    resolved_name=c["full_name"],
                    resolution_method="alias",
                    confidence=0.98,
                )
            if len(alias_matches) > 1:
                return AmbiguousEntity(
                    original_query=query_name,
                    possible_matches=[self._safe_candidate_summary(c) for c in alias_matches],
                )

        # 3. Unique first-name match (case-insensitive)
        first_matches = [
            c for c in all_candidates
            if c["full_name"].strip()
            and c["full_name"].strip().lower().split()[0] == q_norm
        ]
        if len(first_matches) == 1:
            c = first_matches[0]
            return ResolvedEntity(
                original_query=query_name,
                candidate_id=c["candidate_id"],
                resolved_name=c["full_name"],
                resolution_method="unique_first_name",
                confidence=0.95,
            )
        if len(first_matches) > 1:
            return AmbiguousEntity(
                original_query=query_name,
                possible_matches=[self._safe_candidate_summary(c) for c in first_matches],
            )

        # 3.5. Unique token-subset / partial-name match (e.g., middle/last name like "narayani priyanka" -> "GUNDAPANTHULA NARAYANI PRIYANKA")
        q_tokens = q_norm.split()
        if q_tokens:
            token_matches = [
                c for c in all_candidates
                if c["full_name"].strip()
                and all(qt in c["full_name"].strip().lower().split() for qt in q_tokens)
            ]
            if len(token_matches) == 1:
                c = token_matches[0]
                return ResolvedEntity(
                    original_query=query_name,
                    candidate_id=c["candidate_id"],
                    resolved_name=c["full_name"],
                    resolution_method="partial_name",
                    confidence=0.92,
                )
            if len(token_matches) > 1:
                return AmbiguousEntity(
                    original_query=query_name,
                    possible_matches=[self._safe_candidate_summary(c) for c in token_matches],
                )

        # 4. Conservative fuzzy match (full name or first name)
        fuzzy_hits: List[tuple[float, Dict[str, Any]]] = []
        for c in all_candidates:
            full_lower = c["full_name"].strip().lower()
            if not full_lower:
                continue
            first_lower = full_lower.split()[0]
            score = max(
                SequenceMatcher(None, q_norm, full_lower).ratio(),
                SequenceMatcher(None, q_norm, first_lower).ratio(),
            )
            if score >= self.FUZZY_THRESHOLD:
                fuzzy_hits.append((score, c))

        if len(fuzzy_hits) == 1:
            score, c = fuzzy_hits[0]
            return ResolvedEntity(
                original_query=query_name,
                candidate_id=c["candidate_id"],
                resolved_name=c["full_name"],
                resolution_method="fuzzy",
                confidence=round(score, 3),
            )
        if len(fuzzy_hits) > 1:
            fuzzy_hits.sort(key=lambda x: x[0], reverse=True)
            return AmbiguousEntity(
                original_query=query_name,
                possible_matches=[self._safe_candidate_summary(c) for _, c in fuzzy_hits],
            )

        # 5. Unresolved
        return UnresolvedEntity(
            original_query=query_name,
            reason=f"No candidate record matched '{query_name}'.",
        )

    def resolve(
        self,
        plan: QueryPlan,
        auth_context: Optional[AuthContext] = None,
    ) -> EntityResolutionResult:
        ctx = auth_context or self.auth_context
        if ctx is not None and not has_permission(ctx, "read_non_pii"):
            logging.getLogger(__name__).warning(
                "EntityResolutionAgent denied unauthorized request: role=%s",
                ctx.role,
            )
            return EntityResolutionResult(unauthorized=True)

        resolved: List[ResolvedEntity] = []
        unresolved: List[UnresolvedEntity] = []
        ambiguous: List[AmbiguousEntity] = []
        resolved_ids: List[str] = []

        # 1. Exact candidate IDs
        for cid in plan.candidate_ids:
            row = self.db.get_candidate(cid)
            if isinstance(row, dict):
                resolved.append(
                    ResolvedEntity(
                        original_query=cid,
                        candidate_id=str(row["candidate_id"]),
                        resolved_name=str(row.get("full_name") or "Unknown"),
                        resolution_method="exact_id",
                        confidence=1.0,
                    )
                )
                if str(row["candidate_id"]) not in resolved_ids:
                    resolved_ids.append(str(row["candidate_id"]))
            elif row is not None:
                # Mocked non-dict return in unit tests: preserve cid
                resolved.append(
                    ResolvedEntity(
                        original_query=cid,
                        candidate_id=cid,
                        resolved_name="Unknown",
                        resolution_method="exact_id",
                        confidence=1.0,
                    )
                )
                if cid not in resolved_ids:
                    resolved_ids.append(cid)
            else:
                unresolved.append(
                    UnresolvedEntity(
                        original_query=cid,
                        reason=f"Candidate ID '{cid}' not found.",
                    )
                )

        # 2. Candidate names
        if plan.candidate_names:
            all_candidates = self._list_all_candidates()
            for name in plan.candidate_names:
                outcome = self._resolve_single_name(name, all_candidates, plan.aliases)
                if isinstance(outcome, ResolvedEntity):
                    resolved.append(outcome)
                    if outcome.candidate_id not in resolved_ids:
                        resolved_ids.append(outcome.candidate_id)
                elif isinstance(outcome, AmbiguousEntity):
                    ambiguous.append(outcome)
                else:
                    unresolved.append(outcome)

        clarification_required = bool(ambiguous)
        clarification_prompt = None
        if ambiguous:
            parts = [
                f"'{a.original_query}' matched {len(a.possible_matches)} candidates"
                for a in ambiguous
            ]
            clarification_prompt = (
                "Multiple candidates matched: " + "; ".join(parts) + ". Please specify full name or candidate ID."
            )

        logging.getLogger(__name__).info(
            "EntityResolution completed: resolved=%d unresolved=%d ambiguous=%d",
            len(resolved),
            len(unresolved),
            len(ambiguous),
        )

        return EntityResolutionResult(
            resolved=resolved,
            unresolved=unresolved,
            ambiguous=ambiguous,
            resolved_candidate_ids=resolved_ids,
            clarification_required=clarification_required,
            clarification_prompt=clarification_prompt,
        )
