"""
Phase 5: Centralized PlannerAgent.
Classifies HR requests deterministically and builds dependency-aware
RecruitmentExecutionPlan objects using only ALLOWED_MCP_TOOLS.
"""
import re
from typing import List, Optional
import uuid

from schemas.planner_schema import (
    OperationIntent,
    OperationType,
    PlannedTask,
    RecruitmentExecutionPlan,
)


class PlannerAgent:
    KNOWN_SKILLS = [
        "python", "django", "fastapi", "java", "spring boot", "postgresql",
        "sql", "react", "node.js", "aws", "docker", "microservices",
    ]

    def classify_intent(self, question: str) -> OperationIntent:
        clean = (question or "").strip()
        if not clean:
            return OperationIntent(
                operation_type=OperationType.UNKNOWN,
                description="Empty request",
                requires_clarification=True,
                clarification_questions=["Please enter a recruitment request."],
            )

        q = clean.lower()
        skills = [s for s in self.KNOWN_SKILLS if re.search(rf"\b{re.escape(s)}\b", q)]

        if "schedule" in q and "interview" in q:
            missing = []
            if not re.search(r"\b(utc|ist|asia/kolkata|asia\s+kolkata|kolkata|america/|europe/|pst|est)\b", q):
                missing.append("timezone (e.g., Asia/Kolkata)")
            clar_qs = [f"Please provide: {', '.join(missing)}."] if missing else []
            return OperationIntent(
                operation_type=OperationType.INTERVIEW_SCHEDULING,
                description="Schedule candidate interview via Calendar & Meet",
                requested_entities={"raw_question": clean},
                requires_clarification=bool(missing),
                clarification_questions=clar_qs,
            )

        if "email" in q or "mail" in q or ("send" in q and any(k in q for k in ("shortlist", "offer", "invite", "invitation", "reject", "meet link"))):
            return OperationIntent(
                operation_type=OperationType.INTERVIEW_EMAIL,
                description="Draft/send candidate email (requires HR approval)",
                requested_entities={"raw_question": clean},
                requires_authentication=True,
                confidence=0.88,
            )

        if "find" in q and "compare" in q:
            return OperationIntent(
                operation_type=OperationType.MULTI_STEP_RECRUITMENT,
                description="Multi-step search, job resolution, and candidate comparison",
                requested_entities={"skills": skills, "raw_question": clean},
            )

        if "compare" in q:
            return OperationIntent(
                operation_type=OperationType.CANDIDATE_COMPARISON,
                description="Compare candidates for a job",
                requested_entities={"raw_question": clean},
            )

        if any(
            w in q
            for w in [
                "phone",
                "contact",
                "email",
                "address",
                "project",
                "education",
                "qualification",
                "degree",
                "college",
                "university",
                "skill",
                "experience",
                "course",
                "hobby",
                "hobbies",
                "interest",
                "certification",
            ]
        ):
            req_fields = []
            if "phone" in q:
                req_fields.append("phone")
            if "email" in q:
                req_fields.append("email")
            if "address" in q or "location" in q:
                req_fields.append("location")
            if "project" in q:
                req_fields.append("projects")
            if "skill" in q:
                req_fields.append("skills")
            if "experience" in q:
                req_fields.append("experience")
            if any(w in q for w in ["education", "qualification", "degree", "college", "university"]):
                req_fields.append("education")
            if any(w in q for w in ["course", "certification"]):
                req_fields.append("courses")
            if any(w in q for w in ["hobby", "hobbies", "interest"]):
                req_fields.append("hobbies")

            stop = {
                "give", "giveme", "me", "the", "phone", "number", "numbers", "address", "project",
                "projects", "list", "details", "of", "and", "show", "email", "skills",
                "experience", "education", "qualification", "qualifications", "degree",
                "college", "university", "course", "courses", "hobby", "hobbies",
                "interest", "interests", "certification", "certifications",
                "what", "is", "are", "for", "contact", "only",
            }
            cleaned_q = re.sub(r"'s\b", "", clean)
            names = [
                n for n in re.findall(r"\b([A-Z][a-z]+)\b", cleaned_q)
                if n.lower() not in stop
            ]
            if not names:
                names = [
                    n for n in re.findall(r"\b([a-zA-Z]{3,})\b", cleaned_q)
                    if n.lower() not in stop
                ]
            has_pii = any(f in req_fields for f in ("phone", "email", "location"))
            return OperationIntent(
                operation_type=OperationType.CANDIDATE_CONTACT if has_pii else OperationType.CANDIDATE_PROFILE,
                description="Retrieve authorized candidate contact/profile details",
                requested_fields=req_fields or ["phone"],
                requested_entities={"raw_question": clean, "candidate_names": names},
            )

        if any(w in q for w in ["overview", "analytics", "performance", "how many", "statistics"]):
            return OperationIntent(
                operation_type=OperationType.RECRUITMENT_ANALYTICS,
                description="Retrieve recruitment & screening analytics",
            )

        if any(w in q for w in ["screening history", "screening details", "previous screening"]):
            return OperationIntent(
                operation_type=OperationType.SCREENING_HISTORY,
                description="Retrieve historical screening runs",
            )

        if skills or any(w in q for w in ["find", "search", "candidates"]):
            return OperationIntent(
                operation_type=OperationType.CANDIDATE_SEARCH,
                description="Search candidates",
                requested_entities={"skills": skills},
            )

        return OperationIntent(
            operation_type=OperationType.UNKNOWN,
            description="Unrecognized request",
            requires_clarification=True,
            clarification_questions=["Could you clarify whether you want to search candidates, compare, view analytics, or schedule an interview?"],
        )

    def build_plan(
        self,
        question: str,
        operation_id: Optional[str] = None,
    ) -> RecruitmentExecutionPlan:
        op_id = operation_id or str(uuid.uuid4())
        intent = self.classify_intent(question)
        tasks: List[PlannedTask] = []
        approval_required = False

        if intent.operation_type == OperationType.CANDIDATE_SEARCH:
            tasks.append(PlannedTask(
                task_id="t1_search",
                agent_name="RecruitmentSpecialist",
                mcp_server="recruitment",
                tool_name="search_candidates",
                input_data={"skills": intent.requested_entities.get("skills") or None},
                execution_order=1,
            ))

        elif intent.operation_type == OperationType.RECRUITMENT_ANALYTICS:
            tasks.extend([
                PlannedTask(
                    task_id="t1_overview",
                    agent_name="AnalyticsSpecialist",
                    mcp_server="analytics",
                    tool_name="get_recruitment_overview",
                    execution_order=1,
                ),
                PlannedTask(
                    task_id="t2_screening_stats",
                    agent_name="AnalyticsSpecialist",
                    mcp_server="analytics",
                    tool_name="get_screening_analytics",
                    execution_order=1,
                ),
            ])

        elif intent.operation_type == OperationType.SCREENING_HISTORY:
            tasks.append(PlannedTask(
                task_id="t1_history",
                agent_name="RecruitmentSpecialist",
                mcp_server="recruitment",
                tool_name="get_screening_history",
                execution_order=1,
            ))

        elif intent.operation_type in {OperationType.CANDIDATE_CONTACT, OperationType.CANDIDATE_PROFILE}:
            names = intent.requested_entities.get("candidate_names") or []
            if names:
                tasks.append(PlannedTask(
                    task_id="t1_resolve",
                    agent_name="RecruitmentSpecialist",
                    mcp_server="recruitment",
                    tool_name="resolve_candidate_identity",
                    input_data={"names": names},
                    execution_order=1,
                ))
            is_contact = intent.operation_type == OperationType.CANDIDATE_CONTACT
            tasks.append(PlannedTask(
                task_id="t2_contact" if names else "t1_contact",
                agent_name="RecruitmentSpecialist",
                mcp_server="recruitment",
                tool_name="get_candidate_contact" if is_contact else "get_candidate_profile",
                input_data={"candidate_id": intent.requested_entities.get("candidate_id", "")},
                dependencies=["t1_resolve"] if names else [],
                execution_order=2 if names else 1,
                requires_authentication=is_contact,
            ))

        elif intent.operation_type == OperationType.CANDIDATE_COMPARISON:
            tasks.extend([
                PlannedTask(
                    task_id="t1_jobs",
                    agent_name="RecruitmentSpecialist",
                    mcp_server="recruitment",
                    tool_name="list_jobs",
                    execution_order=1,
                ),
                PlannedTask(
                    task_id="t2_compare",
                    agent_name="ScreeningSpecialist",
                    mcp_server="screening",
                    tool_name="compare_candidate_screening_results",
                    dependencies=["t1_jobs"],
                    execution_order=2,
                ),
            ])

        elif intent.operation_type == OperationType.MULTI_STEP_RECRUITMENT:
            tasks.extend([
                PlannedTask(
                    task_id="t1_search",
                    agent_name="RecruitmentSpecialist",
                    mcp_server="recruitment",
                    tool_name="search_candidates",
                    input_data={"skills": intent.requested_entities.get("skills") or None},
                    execution_order=1,
                ),
                PlannedTask(
                    task_id="t2_jobs",
                    agent_name="RecruitmentSpecialist",
                    mcp_server="recruitment",
                    tool_name="list_jobs",
                    execution_order=1,
                ),
                PlannedTask(
                    task_id="t3_compare",
                    agent_name="ScreeningSpecialist",
                    mcp_server="screening",
                    tool_name="compare_candidate_screening_results",
                    dependencies=["t1_search", "t2_jobs"],
                    execution_order=2,
                ),
            ])

        elif intent.operation_type == OperationType.INTERVIEW_SCHEDULING:
            from datetime import datetime, timedelta
            from zoneinfo import ZoneInfo

            q_low = question.lower()
            tz_name = "Asia/Kolkata" if ("ist" in q_low or "asia/kolkata" in q_low or "kolkata" in q_low) else "UTC"
            tz = ZoneInfo(tz_name)
            base_date = datetime.now(tz).date()
            if "tomorrow" in q_low:
                base_date = base_date + timedelta(days=1)

            hour, minute = 11, 0
            t_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", q_low)
            if t_match:
                h = int(t_match.group(1))
                m = int(t_match.group(2) or 0)
                ampm = t_match.group(3)
                if ampm == "pm" and h != 12:
                    h += 12
                elif ampm == "am" and h == 12:
                    h = 0
                hour, minute = h, m

            dur_match = re.search(r"(\d+)\s*[-\s]?minute", q_low)
            duration_mins = int(dur_match.group(1)) if dur_match else 30

            start_dt = datetime(base_date.year, base_date.month, base_date.day, hour, minute, tzinfo=tz)
            end_dt = start_dt + timedelta(minutes=duration_mins)

            candidate_id = ""
            candidate_name = "Candidate"
            cand_match = re.search(r"\bwith\s+([A-Za-z][A-Za-z0-9_.\- ]{1,40}?)(?:\s+with\b|\s+at\b|\s+on\b|$)", question, re.IGNORECASE)
            if cand_match:
                candidate_name = cand_match.group(1).strip()
            try:
                from services.db_service import DatabaseService
                _db = DatabaseService()
                with _db.connection() as _conn:
                    _row = _conn.execute(
                        "SELECT candidate_id, full_name FROM candidates WHERE lower(full_name) LIKE ? LIMIT 1",
                        (f"%{candidate_name.lower()}%",),
                    ).fetchone()
                    if _row:
                        candidate_id = _row[0]
                        candidate_name = _row[1]
            except Exception:
                pass

            approval_required = True
            tasks.extend([
                PlannedTask(
                    task_id="t1_check_avail",
                    agent_name="InterviewOperationsSpecialist",
                    mcp_server="calendar",
                    tool_name="check_calendar_availability",
                    input_data={
                        "start_datetime": start_dt.isoformat(),
                        "end_datetime": end_dt.isoformat(),
                        "timezone": tz_name,
                    },
                    execution_order=1,
                    requires_authentication=True,
                ),
                PlannedTask(
                    task_id="t2_prepare_event",
                    agent_name="InterviewOperationsSpecialist",
                    mcp_server="calendar",
                    tool_name="prepare_interview_event",
                    input_data={
                        "candidate_id": candidate_id,
                        "candidate_name": candidate_name,
                        "start_datetime": start_dt.isoformat(),
                        "duration_minutes": duration_mins,
                        "timezone": tz_name,
                        "title": f"Interview with {candidate_name}",
                        "operation_id": op_id,
                    },
                    dependencies=["t1_check_avail"],
                    execution_order=2,
                    requires_authentication=True,
                ),
                PlannedTask(
                    task_id="t2_create_event",
                    agent_name="InterviewOperationsSpecialist",
                    mcp_server="calendar",
                    tool_name="create_interview_event",
                    dependencies=["t2_prepare_event"],
                    execution_order=3,
                    requires_authentication=True,
                    requires_human_approval=True,
                ),
            ])

        elif intent.operation_type == OperationType.INTERVIEW_EMAIL:
            from difflib import get_close_matches

            candidate_id = ""
            candidate_name = "Candidate"
            try:
                from services.db_service import DatabaseService
                _db = DatabaseService()
                with _db.connection() as _conn:
                    _rows = _conn.execute("SELECT candidate_id, full_name FROM candidates").fetchall()
                q_tokens = re.findall(r"[a-z]{3,}", question.lower())
                for cid, fname in _rows:
                    name_parts = [p.lower() for p in str(fname or "").split() if len(p) >= 3]
                    if any(p in question.lower() for p in name_parts) or any(get_close_matches(p, q_tokens, n=1, cutoff=0.8) for p in name_parts):
                        candidate_id = cid
                        candidate_name = fname
                        break
            except Exception:
                pass

            approval_required = True
            tasks.extend([
                PlannedTask(
                    task_id="t1_draft_email",
                    agent_name="InterviewOperationsSpecialist",
                    mcp_server="email",
                    tool_name="draft_custom_candidate_email",
                    input_data={
                        "candidate_id": candidate_id,
                        "candidate_name": candidate_name,
                        "hr_prompt": question,
                        "operation_id": op_id,
                    },
                    execution_order=1,
                    requires_authentication=True,
                ),
                PlannedTask(
                    task_id="t2_send_email",
                    agent_name="InterviewOperationsSpecialist",
                    mcp_server="email",
                    tool_name="send_custom_candidate_email",
                    dependencies=["t1_draft_email"],
                    execution_order=2,
                    requires_authentication=True,
                    requires_human_approval=True,
                ),
            ])

        return RecruitmentExecutionPlan(
            operation_id=op_id,
            intent=intent,
            tasks=tasks,
            overall_status="CLARIFICATION_NEEDED" if intent.requires_clarification else "PLANNED",
            approval_required=approval_required,
            approval_status="PENDING" if approval_required else "NOT_REQUIRED",
        )

