"""
Agent 5: ResponseGenerationAgent
Formats verified retrieval/comparison data into recruiter-friendly AssistantResponse
using deterministic templates (zero unnecessary LLM calls).
"""
from typing import Any, Dict, List, Optional

from schemas.assistant_schema import (
    AssistantIntent,
    AssistantResponse,
    Citation,
    ExecutionMetrics,
    QueryPlan,
)
from schemas.evaluation_schema import CandidateEvaluationReport


class ResponseGenerationAgent:
    def generate(
        self,
        plan: QueryPlan,
        verified_data: Dict[str, Any],
        citations: List[Citation],
        comparison_result: Optional[Dict[str, Any]] = None,
        metrics: Optional[ExecutionMetrics] = None,
    ) -> AssistantResponse:
        eff_metrics = metrics or ExecutionMetrics()

        if plan.is_ambiguous:
            return AssistantResponse(
                answer_text=plan.clarification_prompt or "Could you please clarify your request?",
                intent=AssistantIntent.CLARIFICATION_NEEDED,
                needs_clarification=True,
                metrics=eff_metrics,
            )

        if verified_data.get("ambiguous_candidates"):
            names = ", ".join(c["full_name"] for c in verified_data["ambiguous_candidates"])
            return AssistantResponse(
                answer_text=f"Multiple candidates matched: {names}. Please specify which candidate you mean.",
                intent=AssistantIntent.CLARIFICATION_NEEDED,
                needs_clarification=True,
                metrics=eff_metrics,
            )

        if plan.intent == AssistantIntent.ANALYTICS:
            summary = verified_data.get("summary", {})
            dist = verified_data.get("score_distribution", {})
            text = (
                f"**Recruitment Summary**: {summary.get('total_jobs', 0)} jobs, "
                f"{summary.get('unique_candidates', 0)} unique candidates, "
                f"{summary.get('total_screening_runs', 0)} screening runs, "
                f"{summary.get('total_evaluations', 0)} evaluations "
                f"(avg score: {summary.get('average_match_score', 0.0)}%).\n\n"
                f"**Score Distribution**: {dist}"
            )
            return AssistantResponse(answer_text=text, intent=plan.intent, metrics=eff_metrics)

        if plan.intent == AssistantIntent.COMPARE_CANDIDATES and comparison_result:
            cands = comparison_result.get("candidates", [])
            if not cands:
                return AssistantResponse(
                    answer_text=comparison_result.get("error", "No evaluations found to compare."),
                    intent=plan.intent,
                    metrics=eff_metrics,
                )
            lines = [f"**Comparison for {comparison_result.get('job_title', 'Job')}** (Run `{comparison_result.get('run_id')}`):"]
            for c in cands:
                lines.append(f"- **{c['candidate_name']}**: {c['overall_match_score']}% (Mandatory: {c['mandatory_score']}%, Optional: {c['optional_score']}%)")
            return AssistantResponse(
                answer_text="\n".join(lines),
                intent=plan.intent,
                comparison_table=comparison_result,
                citations=citations,
                referenced_candidate_ids=[c["candidate_id"] for c in cands],
                referenced_job_id=comparison_result.get("job_id"),
                metrics=eff_metrics,
            )

        if plan.intent in {AssistantIntent.CANDIDATE_PROFILE, AssistantIntent.EXPLAIN_SCORE, AssistantIntent.SCREENING_HISTORY}:
            candidates_data = verified_data.get("candidates_data") or []
            if len(candidates_data) > 1 and plan.intent == AssistantIntent.CANDIDATE_PROFILE:
                fields = set(plan.requested_fields or ["all"])
                lines: List[str] = []
                ref_ids: List[str] = []
                for entry in candidates_data:
                    c_profile = entry.get("profile") or {}
                    c_contact = entry.get("contact") or {}
                    c_cid = entry.get("candidate_id")
                    c_name = c_profile.get("full_name") or entry.get("candidate_name") or c_cid or "Unknown"
                    if c_cid:
                        ref_ids.append(c_cid)
                    if fields == {"phone"}:
                        if entry.get("contact_unauthorized"):
                            lines.append(f"- **{c_name} – Phone**: Unauthorized (HR authentication required)")
                        else:
                            val = c_contact.get("phone")
                            lines.append(f"- **{c_name} – Phone**: {val or 'Not available in the uploaded resume.'}")
                    elif fields == {"email"}:
                        if entry.get("contact_unauthorized"):
                            lines.append(f"- **{c_name} – Email**: Unauthorized (HR authentication required)")
                        else:
                            val = c_contact.get("email")
                            lines.append(f"- **{c_name} – Email**: {val or 'Not available in the uploaded resume.'}")
                    else:
                        item_parts = [f"**{c_name}** (`{c_cid}`)"]
                        if "all" in fields or "phone" in fields:
                            item_parts.append(f"Phone: {c_contact.get('phone') or 'N/A'}")
                        if "all" in fields or "email" in fields:
                            item_parts.append(f"Email: {c_contact.get('email') or 'N/A'}")
                        if "all" in fields or "address" in fields:
                            addr_val = c_contact.get("address") or c_profile.get("address") or c_profile.get("location")
                            if not addr_val and c_cid:
                                import re as _re
                                _cand_chunks = [ch.chunk_text for ch in (citations or []) if getattr(ch, "candidate_id", None) == c_cid]
                                for _txt in _cand_chunks:
                                    for _line in _txt.splitlines():
                                        _ln = _line.strip()
                                        if not _ln or len(_ln) > 160:
                                            continue
                                        if _re.search(r"\b(address|location|residence|pin\s*code|h\.?\s*no|d\.?\s*no|flat|street|road|nagar|colony|dist|district|hyderabad|bangalore|bengaluru|chennai|mumbai|delhi|pune|kolkata|india|andhra|telangana|karnataka|tamil|maharashtra|vijayawada|visakhapatnam|guntur|tirupati)\b|\b\d{6}\b", _ln, _re.I):
                                            addr_val = _re.sub(r"^(address|location)\s*[:\-]\s*", "", _ln, flags=_re.I).strip()
                                            break
                                    if addr_val:
                                        break
                            item_parts.append(f"Address: {addr_val or 'Not available in the uploaded resume.'}")
                        if "all" in fields or "projects" in fields:
                            projs = c_profile.get("projects") or []
                            if projs:
                                proj_str = "; ".join(
                                    f"{p.get('name', 'Project')}: {p.get('description') or ''}".strip(": ")
                                    for p in projs
                                )
                            else:
                                proj_str = "Not available in the uploaded resume."
                            item_parts.append(f"Projects: {proj_str}")
                        if "all" in fields or "education" in fields:
                            edu_list = c_profile.get("education") or []
                            edu_str = ""
                            if edu_list:
                                edu_str = "; ".join(
                                    f"{e.get('degree', '')} ({e.get('institution', '')}) {e.get('gpa_or_percentage', '')}".strip()
                                    for e in edu_list if isinstance(e, dict)
                                )
                            if not edu_str and c_cid:
                                import re as _re
                                _edu_lines = []
                                for _ch in (citations or []):
                                    if getattr(_ch, "candidate_id", None) != c_cid:
                                        continue
                                    for _line in _ch.chunk_text.splitlines():
                                        _ln = _line.strip()
                                        if _ln and len(_ln) <= 180 and _re.search(
                                            r"\b(b\.?tech|m\.?tech|b\.?e|m\.?e|b\.?sc|m\.?sc|mba|mca|bachelor|master|diploma|cgpa|gpa|percentage|university|college|institute)\b|\d{2}(?:\.\d+)?\s*%",
                                            _ln,
                                            _re.I,
                                        ):
                                            _edu_lines.append(_ln)
                                if _edu_lines:
                                    edu_str = " | ".join(_edu_lines[:3])
                            item_parts.append(f"Education: {edu_str or 'Not available in the uploaded resume.'}")
                        if "all" in fields or "skills" in fields:
                            skills_list = c_profile.get("skills") or []
                            item_parts.append(f"Skills: {', '.join(skills_list) if skills_list else 'N/A'}")
                        lines.append("- " + " | ".join(item_parts))
                return AssistantResponse(
                    answer_text="\n".join(lines),
                    intent=plan.intent,
                    citations=citations,
                    referenced_candidate_ids=ref_ids,
                    metrics=eff_metrics,
                )

            profile = verified_data.get("profile")
            contact = verified_data.get("contact") or {}
            evaluation = verified_data.get("evaluation")
            history = verified_data.get("history", [])
            if not profile and not evaluation:
                return AssistantResponse(
                    answer_text="No matching candidate record was found.",
                    intent=plan.intent,
                    metrics=eff_metrics,
                )
            cid = verified_data.get("candidate_id")
            name = profile["full_name"] if profile else evaluation.candidate_name
            parts = [f"**{name} – Candidate Profile** (`{cid}`)"]

            if plan.intent == AssistantIntent.CANDIDATE_PROFILE and profile:
                fields = set(plan.requested_fields or ["all"])
                is_strict_only = "only" in (plan.raw_question or "").lower()
                is_unauth = bool(verified_data.get("contact_unauthorized"))
                if fields == {"phone"}:
                    if is_unauth:
                        answer = "Unauthorized: HR authentication is required to view candidate contact details."
                    else:
                        phone_val = contact.get("phone") if contact else None
                        answer = (
                            phone_val
                            if (is_strict_only and phone_val)
                            else (f"**{name} – Phone**: {phone_val}" if phone_val else "Not available in the uploaded resume.")
                        )
                    return AssistantResponse(
                        answer_text=answer,
                        intent=plan.intent,
                        referenced_candidate_ids=[cid] if cid else [],
                        metrics=eff_metrics,
                    )
                if fields == {"address"}:
                    addr_val = (contact.get("address") if contact else None) or profile.get("address") or profile.get("location")
                    if not addr_val and cid:
                        import re as _re
                        for _ch in (citations or []):
                            if getattr(_ch, "candidate_id", None) != cid:
                                continue
                            for _line in _ch.chunk_text.splitlines():
                                _ln = _line.strip()
                                if _ln and len(_ln) <= 160 and _re.search(
                                    r"\b(address|location|residence|pin\s*code|h\.?\s*no|d\.?\s*no|flat|street|road|nagar|colony|dist|district|hyderabad|bangalore|bengaluru|chennai|mumbai|delhi|pune|kolkata|india|andhra|telangana|karnataka|tamil|maharashtra|vijayawada|visakhapatnam|guntur|tirupati)\b|\b\d{6}\b",
                                    _ln,
                                    _re.I,
                                ):
                                    addr_val = _re.sub(r"^(address|location)\s*[:\-]\s*", "", _ln, flags=_re.I).strip()
                                    break
                            if addr_val:
                                break
                    return AssistantResponse(
                        answer_text=f"**{name} – Address**: {addr_val}" if addr_val else f"**{name} – Address**: Not available in the uploaded resume.",
                        intent=plan.intent,
                        referenced_candidate_ids=[cid] if cid else [],
                        metrics=eff_metrics,
                    )
                if fields == {"education"}:
                    edu_list = profile.get("education") or []
                    edu_str = "; ".join(
                        f"{e.get('degree', '')} ({e.get('institution', '')}) {e.get('gpa_or_percentage', '')}".strip()
                        for e in edu_list if isinstance(e, dict)
                    ) if edu_list else ""
                    if not edu_str and cid:
                        import re as _re
                        _edu_lines = []
                        for _ch in (citations or []):
                            if getattr(_ch, "candidate_id", None) != cid:
                                continue
                            for _line in _ch.chunk_text.splitlines():
                                _ln = _line.strip()
                                if _ln and len(_ln) <= 180 and _re.search(
                                    r"\b(b\.?tech|m\.?tech|b\.?e|m\.?e|b\.?sc|m\.?sc|mba|mca|bachelor|master|diploma|cgpa|gpa|percentage|university|college|institute)\b|\d{2}(?:\.\d+)?\s*%",
                                    _ln,
                                    _re.I,
                                ):
                                    _edu_lines.append(_ln)
                        if _edu_lines:
                            edu_str = " | ".join(_edu_lines[:3])
                    return AssistantResponse(
                        answer_text=f"**{name} – Education**: {edu_str}" if edu_str else f"**{name} – Education**: Not available in the uploaded resume.",
                        intent=plan.intent,
                        referenced_candidate_ids=[cid] if cid else [],
                        metrics=eff_metrics,
                    )
                if fields == {"email"}:
                    if is_unauth:
                        answer = "Unauthorized: HR authentication is required to view candidate contact details."
                    else:
                        email_val = contact.get("email") if contact else None
                        answer = (
                            email_val
                            if (is_strict_only and email_val)
                            else (f"**{name} – Email**: {email_val}" if email_val else "Not available in the uploaded resume.")
                        )
                    return AssistantResponse(
                        answer_text=answer,
                        intent=plan.intent,
                        referenced_candidate_ids=[cid] if cid else [],
                        metrics=eff_metrics,
                    )
                if fields == {"address"}:
                    addr_val = (contact.get("address") if contact else None) or profile.get("address") or profile.get("location")
                    if not addr_val and cid:
                        import re as _re
                        for _ch in (citations or []):
                            if getattr(_ch, "candidate_id", None) != cid:
                                continue
                            for _line in _ch.chunk_text.splitlines():
                                _ln = _line.strip()
                                if _ln and len(_ln) <= 160 and _re.search(
                                    r"\b(address|location|residence|pin\s*code|h\.?\s*no|d\.?\s*no|flat|street|road|nagar|colony|dist|district|hyderabad|bangalore|bengaluru|chennai|mumbai|delhi|pune|kolkata|india|andhra|telangana|karnataka|tamil|maharashtra|vijayawada|visakhapatnam|guntur|tirupati)\b|\b\d{6}\b",
                                    _ln,
                                    _re.I,
                                ):
                                    addr_val = _re.sub(r"^(address|location)\s*[:\-]\s*", "", _ln, flags=_re.I).strip()
                                    break
                            if addr_val:
                                break
                    return AssistantResponse(
                        answer_text=f"**{name} – Address**: {addr_val}" if addr_val else f"**{name} – Address**: Not available in the uploaded resume.",
                        intent=plan.intent,
                        referenced_candidate_ids=[cid] if cid else [],
                        metrics=eff_metrics,
                    )
                if fields == {"education"}:
                    edu_list = profile.get("education") or []
                    edu_str = "; ".join(
                        f"{e.get('degree', '')} ({e.get('institution', '')}) {e.get('gpa_or_percentage', '')}".strip()
                        for e in edu_list if isinstance(e, dict)
                    ) if edu_list else ""
                    if not edu_str and cid:
                        import re as _re
                        _edu_lines = []
                        for _ch in (citations or []):
                            if getattr(_ch, "candidate_id", None) != cid:
                                continue
                            for _line in _ch.chunk_text.splitlines():
                                _ln = _line.strip()
                                if _ln and len(_ln) <= 180 and _re.search(
                                    r"\b(b\.?tech|m\.?tech|b\.?e|m\.?e|b\.?sc|m\.?sc|mba|mca|bachelor|master|diploma|cgpa|gpa|percentage|university|college|institute)\b|\d{2}(?:\.\d+)?\s*%",
                                    _ln,
                                    _re.I,
                                ):
                                    _edu_lines.append(_ln)
                        if _edu_lines:
                            edu_str = " | ".join(_edu_lines[:3])
                    return AssistantResponse(
                        answer_text=f"**{name} – Education**: {edu_str}" if edu_str else f"**{name} – Education**: Not available in the uploaded resume.",
                        intent=plan.intent,
                        referenced_candidate_ids=[cid] if cid else [],
                        metrics=eff_metrics,
                    )

                if "all" in fields or "email" in fields:
                    email_val = contact.get("email") if contact else None
                    parts.append(f"- **Email**: {email_val or 'Not available in the uploaded resume or unauthorized.'}")
                if "all" in fields or "phone" in fields:
                    phone_val = contact.get("phone") if contact else None
                    if "phone" in fields:
                        parts.append(f"- **Phone**: {phone_val or 'Not available in the uploaded resume or unauthorized.'}")
                if "all" in fields or "address" in fields:
                    addr_val = (contact.get("address") if contact else None) or profile.get("address") or profile.get("location")
                    if "address" in fields:
                        parts.append(f"- **Address**: {addr_val or 'Not available in the uploaded resume.'}")

                if "all" in fields or "projects" in fields:
                    projects = profile.get("projects") or []
                    if projects:
                        proj_lines = ["- **Projects**:"]
                        for p in projects:
                            techs = ", ".join(p.get("technologies") or []) or "Not specified"
                            desc = p.get("description") or "No description provided."
                            proj_lines.append(f"  - **{p.get('name', 'Unnamed Project')}**: {desc} *(Technologies: {techs})*")
                        parts.append("\n".join(proj_lines))
                    else:
                        parts.append("- **Projects**: Not available in the uploaded resume.")

                if "all" in fields or "skills" in fields:
                    skills = profile.get("skills") or []
                    parts.append(f"- **Skills**: {', '.join(skills) if skills else 'Not available in the uploaded resume.'}")

                if "all" in fields or "experience" in fields:
                    exps = profile.get("experience") or []
                    if exps:
                        exp_str = "; ".join(f"{e.get('title', 'Role')} at {e.get('company', 'Company')}" for e in exps)
                        parts.append(f"- **Experience**: {exp_str}")
                    else:
                        parts.append("- **Experience**: Not available in the uploaded resume.")

                parts.append(f"- **Source**: `{profile.get('source_filename', 'Unavailable')}`")

            if isinstance(evaluation, CandidateEvaluationReport):
                parts.append(
                    f"Score for **{evaluation.job_title}**: **{evaluation.scores.overall_match_score}%** "
                    f"(Mandatory: {evaluation.scores.mandatory_score}%, Optional: {evaluation.scores.optional_score}%)"
                )
                if evaluation.missing_requirements:
                    parts.append(f"Missing requirements: {', '.join(evaluation.missing_requirements)}")
            if history:
                parts.append(f"Total persisted evaluations: {len(history)}")
            return AssistantResponse(
                answer_text="\n\n".join(parts),
                intent=plan.intent,
                citations=citations,
                referenced_candidate_ids=[cid] if cid else [],
                metrics=eff_metrics,
            )

        if plan.intent == AssistantIntent.JOB_QUERY:
            jobs = verified_data.get("jobs", [])
            if not jobs:
                return AssistantResponse(answer_text="No jobs found in the database.", intent=plan.intent, metrics=eff_metrics)
            job_runs = verified_data.get("job_runs", {})
            job_reports = verified_data.get("job_reports", {})
            lines = [f"Found **{len(jobs)}** job(s):"]
            for j in jobs[:5]:
                jid = j["job_id"]
                runs = job_runs.get(jid, [])
                reports = job_reports.get(jid, [])
                if not runs:
                    lines.append(f"- **{j['job_title']}** (`{jid}`): Job exists, but no screening runs have been recorded yet.")
                    continue
                latest = runs[0]
                lines.append(
                    f"### {j['job_title']} ({latest['created_at'][:16].replace('T', ' ')})\n"
                    f"- **Run ID**: `{latest['run_id']}` | **Candidates Screened**: {latest['total_resumes_processed']}"
                )
                if not reports:
                    lines.append("- Screening run exists, but evaluation records are missing.")
                else:
                    for rep in reports:
                        matched = ", ".join(m.requirement_name for m in rep.matched_requirements) or "None"
                        partial = ", ".join(p.requirement_name for p in rep.partially_matched_requirements) or "None"
                        missing = ", ".join(rep.missing_requirements) or "None"
                        lines.append(
                            f"  - **{rep.candidate_name}**: **{rep.scores.overall_match_score}%** "
                            f"(Matched: {matched} | Partial: {partial} | Missing: {missing})"
                        )
            return AssistantResponse(
                answer_text="\n".join(lines),
                intent=plan.intent,
                referenced_job_id=jobs[0]["job_id"],
                metrics=eff_metrics,
            )

        # Default: SEARCH_CANDIDATES
        cands = verified_data.get("candidates", [])
        if not cands:
            return AssistantResponse(
                answer_text="No candidates matched your search criteria.",
                intent=plan.intent,
                metrics=eff_metrics,
            )
        return AssistantResponse(
            answer_text=f"Found **{len(cands)}** matching candidate(s).",
            intent=plan.intent,
            candidate_cards=cands,
            citations=citations,
            referenced_candidate_ids=[c["candidate_id"] for c in cands],
            metrics=eff_metrics,
        )

