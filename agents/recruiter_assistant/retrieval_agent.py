"""
Agent 2: RetrievalAgent
Delegates strictly to Phase 2 services (services/ops/), ResumeRetriever,
KnowledgeGraphAdapter, and authorized MCP tools.
Never duplicates SQL or vector search logic.
"""
import logging
from typing import Any, Dict, List, Optional

from schemas.assistant_schema import (
    AssistantIntent,
    EntityResolutionResult,
    QueryPlan,
    RetrievalCoverageReport,
    RetrievalTask,
)
from services.auth_service import has_permission
from services.ops import (
    AuthContext,
    CandidateRetrievalService,
    CandidateSearchService,
    JobManagementService,
    RecruitmentAnalyticsService,
)


class RetrievalAgent:
    PII_FIELDS = {"phone", "email", "address"}
    RAG_FIELDS = {"projects", "skills", "experience", "education"}

    def __init__(
        self,
        search_service: CandidateSearchService,
        retrieval_service: CandidateRetrievalService,
        job_service: JobManagementService,
        analytics_service: RecruitmentAnalyticsService,
        auth_context: Optional[AuthContext] = None,
        kg_adapter: Optional[Any] = None,
        mcp_adapter: Optional[Any] = None,
    ):
        self.search_svc = search_service
        self.retrieval_svc = retrieval_service
        self.job_svc = job_service
        self.analytics_svc = analytics_service
        self.auth_context = auth_context
        self.kg_adapter = kg_adapter
        self.mcp_adapter = mcp_adapter

    def retrieve(self, plan: QueryPlan) -> Dict[str, Any]:
        intent = plan.intent

        if intent == AssistantIntent.ANALYTICS:
            return {
                "summary": self.analytics_svc.get_recruitment_summary(),
                "job_stats": self.analytics_svc.get_job_statistics(),
                "score_distribution": self.analytics_svc.get_candidate_score_distribution(),
            }

        if intent == AssistantIntent.JOB_QUERY:
            jobs = self.job_svc.list_jobs()
            job_runs: Dict[str, List[Dict[str, Any]]] = {}
            job_candidates: Dict[str, List[Dict[str, Any]]] = {}
            job_reports: Dict[str, List[Any]] = {}
            for j in jobs[:5]:
                jid = j["job_id"]
                runs = self.job_svc.get_job_screening_history(jid)
                job_runs[jid] = runs
                job_candidates[jid] = self.job_svc.get_job_candidates(jid)
                if runs:
                    latest_run_id = runs[0]["run_id"]
                    restored = self.job_svc.db.load_screening_result(latest_run_id)
                    job_reports[jid] = restored.reports if restored else []
                else:
                    job_reports[jid] = []
            return {
                "jobs": jobs,
                "job_runs": job_runs,
                "job_candidates": job_candidates,
                "job_reports": job_reports,
            }

        if intent in {AssistantIntent.CANDIDATE_PROFILE, AssistantIntent.SCREENING_HISTORY, AssistantIntent.EXPLAIN_SCORE}:
            return self._retrieve_candidate_profiles(plan)

        if intent == AssistantIntent.COMPARE_CANDIDATES:
            cids = list(plan.candidate_ids)
            for name in plan.candidate_names:
                matches = self.search_svc.search_by_name(name)
                if matches:
                    cids.append(matches[0]["candidate_id"])
            # Resolve job_id if not provided
            job_id = plan.job_id
            if not job_id:
                jobs = self.job_svc.list_jobs(limit=1)
                job_id = jobs[0]["job_id"] if jobs else None
            return {"candidate_ids": list(dict.fromkeys(cids)), "job_id": job_id}

        # Default: SEARCH_CANDIDATES
        results = self.search_svc.combined_search(
            name=plan.candidate_names[0] if plan.candidate_names else None,
            skills=plan.skills or None,
            experience=plan.experience_keyword,
            min_score=plan.min_score,
            job_id=plan.job_id,
            semantic_query=plan.semantic_query,
        )
        if plan.top_n:
            results = results[: plan.top_n]
        return {"candidates": results}

    def _retrieve_candidate_profiles(
        self,
        plan: QueryPlan,
        entity_resolution: Optional[EntityResolutionResult] = None,
    ) -> Dict[str, Any]:
        # Resolve candidate list: prefer plan.candidate_ids (populated by EntityResolutionAgent),
        # fall back to search_by_name for standalone RetrievalAgent calls.
        cids: List[str] = list(dict.fromkeys(plan.candidate_ids))
        id_to_query: Dict[str, str] = {}
        id_to_name: Dict[str, str] = {}

        if entity_resolution is not None:
            for r in entity_resolution.resolved:
                if r.candidate_id not in cids:
                    cids.append(r.candidate_id)
                id_to_query[r.candidate_id] = r.original_query
                id_to_name[r.candidate_id] = r.resolved_name

        if not cids and plan.candidate_names:
            for name in plan.candidate_names:
                matches = self.search_svc.search_by_name(name)
                if len(matches) == 1:
                    cid = matches[0]["candidate_id"]
                    if cid not in cids:
                        cids.append(cid)
                    id_to_query[cid] = name
                    id_to_name[cid] = matches[0].get("full_name") or name
                elif len(matches) > 1 and len(plan.candidate_names) == 1:
                    return {"ambiguous_candidates": matches}

        if not cids:
            return {"candidates": [], "candidates_data": [], "retrieval_tasks": [], "coverage_report": RetrievalCoverageReport().model_dump()}

        fields = list(dict.fromkeys(plan.requested_fields or ["all"]))
        tasks: List[RetrievalTask] = []
        seen_task_ids: set[str] = set()
        candidates_data: List[Dict[str, Any]] = []

        for cid in cids:
            profile = None
            contact = None
            contact_unauthorized = False
            history = None
            evaluation = None
            rag_chunks: List[Dict[str, Any]] = []
            kg_relations: List[Dict[str, Any]] = []
            cand_error: Optional[str] = None

            try:
                profile = self.retrieval_svc.get_candidate_profile(cid)
                # Tenant boundary check if both auth_context.tenant_id and profile tenant_id exist
                if (
                    self.auth_context is not None
                    and self.auth_context.tenant_id
                    and isinstance(profile, dict)
                    and profile.get("tenant_id")
                    and profile.get("tenant_id") != self.auth_context.tenant_id
                ):
                    profile = None
                    contact_unauthorized = True
            except Exception as exc:
                cand_error = str(exc)

            cand_name = (
                id_to_name.get(cid)
                or (profile.get("full_name") if isinstance(profile, dict) else None)
                or cid
            )
            orig_query = id_to_query.get(cid, cand_name)

            needs_contact = any(f in self.PII_FIELDS or f == "all" for f in fields)
            if needs_contact and not contact_unauthorized:
                if self.auth_context is None or not has_permission(self.auth_context, "read_pii"):
                    contact_unauthorized = True
                else:
                    try:
                        contact = self.retrieval_svc.get_candidate_contact_details(cid, auth_context=self.auth_context)
                    except PermissionError:
                        contact = None
                        contact_unauthorized = True
                    except Exception as exc:
                        cand_error = cand_error or str(exc)

            try:
                history = self.retrieval_svc.get_candidate_screening_history(cid)
                evaluation = self.retrieval_svc.get_candidate_evaluation(cid)
            except Exception as exc:
                cand_error = cand_error or str(exc)

            for field in fields:
                task_id = f"{cid}::{field}"
                if task_id in seen_task_ids:
                    continue
                seen_task_ids.add(task_id)
                task = self._execute_field_task(
                    task_id=task_id,
                    cid=cid,
                    cand_name=cand_name,
                    orig_query=orig_query,
                    field=field,
                    profile=profile,
                    contact=contact,
                    contact_unauthorized=contact_unauthorized,
                    cand_error=cand_error,
                    rag_chunks=rag_chunks,
                    kg_relations=kg_relations,
                    requested_projects=plan.requested_projects,
                )
                tasks.append(task)

            candidates_data.append({
                "candidate_id": cid,
                "candidate_name": cand_name,
                "original_query": orig_query,
                "profile": profile,
                "contact": contact,
                "contact_unauthorized": contact_unauthorized,
                "history": history,
                "evaluation": evaluation,
                "rag_evidence": rag_chunks,
                "kg_relations": kg_relations,
                "error": cand_error,
            })

        # Also account for any unresolved/ambiguous entities from EntityResolutionAgent
        if entity_resolution is not None:
            for u in entity_resolution.unresolved:
                for field in fields:
                    tid = f"unresolved::{u.original_query}::{field}"
                    if tid not in seen_task_ids:
                        seen_task_ids.add(tid)
                        tasks.append(
                            RetrievalTask(
                                task_id=tid,
                                candidate_id="unresolved",
                                candidate_name=u.original_query,
                                original_query=u.original_query,
                                field=field,
                                source="sqlite",
                                status="not_found",
                                error=u.reason,
                            )
                        )
            for a in entity_resolution.ambiguous:
                for field in fields:
                    tid = f"ambiguous::{a.original_query}::{field}"
                    if tid not in seen_task_ids:
                        seen_task_ids.add(tid)
                        tasks.append(
                            RetrievalTask(
                                task_id=tid,
                                candidate_id="ambiguous",
                                candidate_name=a.original_query,
                                original_query=a.original_query,
                                field=field,
                                source="sqlite",
                                status="ambiguous",
                            )
                        )

        coverage = RetrievalCoverageReport(
            total_tasks=len(tasks),
            accounted_for=sum(1 for t in tasks if t.status != "pending"),
            found_count=sum(1 for t in tasks if t.status == "retrieved"),
            not_found_count=sum(1 for t in tasks if t.status == "not_found"),
            ambiguous_count=sum(1 for t in tasks if t.status == "ambiguous"),
            unauthorized_count=sum(1 for t in tasks if t.status == "unauthorized"),
            failed_count=sum(1 for t in tasks if t.status == "failed"),
            tasks=tasks,
        )
        logging.getLogger(__name__).info(
            "RetrievalAgent coverage: total=%d accounted=%d found=%d not_found=%d unauthorized=%d failed=%d",
            coverage.total_tasks,
            coverage.accounted_for,
            coverage.found_count,
            coverage.not_found_count,
            coverage.unauthorized_count,
            coverage.failed_count,
        )

        # Backward-compatible top-level keys for single-candidate callers + multi-candidate payload
        first = candidates_data[0]
        return {
            "candidate_id": first["candidate_id"],
            "profile": first["profile"],
            "contact": first["contact"],
            "contact_unauthorized": first["contact_unauthorized"],
            "history": first["history"],
            "evaluation": first["evaluation"],
            "candidates_data": candidates_data,
            "retrieval_tasks": [t.model_dump() for t in tasks],
            "coverage_report": coverage.model_dump(),
        }

    def _execute_field_task(
        self,
        task_id: str,
        cid: str,
        cand_name: str,
        orig_query: str,
        field: str,
        profile: Optional[Dict[str, Any]],
        contact: Optional[Dict[str, Any]],
        contact_unauthorized: bool,
        cand_error: Optional[str],
        rag_chunks: List[Dict[str, Any]],
        kg_relations: List[Dict[str, Any]],
        requested_projects: List[str],
    ) -> RetrievalTask:
        # 1. Structured PII fields (SQLite authoritative)
        if field in self.PII_FIELDS:
            if contact_unauthorized:
                return RetrievalTask(
                    task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                    original_query=orig_query, field=field, source="sqlite", status="unauthorized",
                )
            if cand_error and contact is None:
                return RetrievalTask(
                    task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                    original_query=orig_query, field=field, source="sqlite", status="failed", error=cand_error,
                )
            val = contact.get(field) if isinstance(contact, dict) else None
            if val and str(val).strip().lower() not in {"unavailable", "none", "n/a", "null", ""}:
                return RetrievalTask(
                    task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                    original_query=orig_query, field=field, source="sqlite", status="retrieved",
                    value=val, evidence_ref=f"sqlite:candidates:{cid}:{field}",
                )
            return RetrievalTask(
                task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                original_query=orig_query, field=field, source="sqlite", status="not_found",
            )

        # 2. RAG / Knowledge Graph fields (projects, skills, experience, education)
        if field in self.RAG_FIELDS:
            retriever = getattr(self.search_svc, "retriever", None)
            if retriever is not None:
                try:
                    query_str = " ".join(requested_projects) if requested_projects else field
                    chunks = retriever.retrieve_for_candidate(candidate_id=cid, query=query_str, top_k=5)
                    # Deduplicate chunks by text/chunk_id
                    seen_texts = {c.get("text") for c in rag_chunks if isinstance(c, dict)}
                    for ch in chunks or []:
                        txt = ch.get("text") if isinstance(ch, dict) else getattr(ch, "text", None)
                        if txt and txt not in seen_texts:
                            seen_texts.add(txt)
                            rag_chunks.append(ch if isinstance(ch, dict) else {"text": txt})
                except Exception as exc:
                    return RetrievalTask(
                        task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                        original_query=orig_query, field=field, source="chromadb", status="failed", error=str(exc),
                    )
            if self.kg_adapter is not None:
                try:
                    rels = self.kg_adapter.get_candidate_relationships(cid)
                    kg_relations.extend(rels or [])
                except Exception as exc:
                    return RetrievalTask(
                        task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                        original_query=orig_query, field=field, source="knowledge_graph", status="failed", error=str(exc),
                    )
            if rag_chunks or kg_relations:
                return RetrievalTask(
                    task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                    original_query=orig_query, field=field,
                    source="chromadb" if rag_chunks else "knowledge_graph",
                    status="retrieved",
                    value=rag_chunks or kg_relations,
                    evidence_ref=f"chromadb:{cid}:{field}",
                )
            return RetrievalTask(
                task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                original_query=orig_query, field=field, source="chromadb", status="not_found",
            )

        # 3. General profile / "all"
        if profile is not None:
            return RetrievalTask(
                task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                original_query=orig_query, field=field, source="sqlite", status="retrieved",
                value=profile, evidence_ref=f"sqlite:candidates:{cid}",
            )
        if cand_error:
            return RetrievalTask(
                task_id=task_id, candidate_id=cid, candidate_name=cand_name,
                original_query=orig_query, field=field, source="sqlite", status="failed", error=cand_error,
            )
        return RetrievalTask(
            task_id=task_id, candidate_id=cid, candidate_name=cand_name,
            original_query=orig_query, field=field, source="sqlite", status="not_found",
        )

