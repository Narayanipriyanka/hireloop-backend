"""
FastAPI REST Foundation (Phase 4.1).
Exposes existing Phase 2 Recruitment Operations services without duplicating logic.
"""
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from api.dependencies import ServiceContainer, get_services, require_hr_auth
from api.feedback_routes import router as feedback_router
from services.ops import AuthContext

app = FastAPI(
    title="AI Recruitment Operations API",
    version="0.1.0",
    description="Local-first REST API wrapping existing recruitment screening & ops services.",
)
app.include_router(feedback_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/candidates/search")
def search_candidates(
    name: Optional[str] = Query(default=None),
    skills: Optional[str] = Query(default=None, description="Comma-separated skills"),
    experience: Optional[str] = Query(default=None),
    min_score: Optional[float] = Query(default=None, ge=0.0, le=100.0),
    job_id: Optional[str] = Query(default=None),
    services: ServiceContainer = Depends(get_services),
) -> Dict[str, Any]:
    skill_list = [s.strip() for s in skills.split(",") if s.strip()] if skills else None
    results = services.search_service.combined_search(
        name=name,
        skills=skill_list,
        experience=experience,
        min_score=min_score,
        job_id=job_id,
    )
    return {"count": len(results), "candidates": results}


@app.get("/api/v1/candidates/{candidate_id}")
def get_candidate_profile(
    candidate_id: str,
    services: ServiceContainer = Depends(get_services),
) -> Dict[str, Any]:
    profile = services.retrieval_service.get_candidate_profile(candidate_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found.")
    return profile


@app.get("/api/v1/candidates/{candidate_id}/contact")
def get_candidate_contact(
    candidate_id: str,
    auth_context: AuthContext = Depends(require_hr_auth),
    services: ServiceContainer = Depends(get_services),
) -> Dict[str, Any]:
    contact = services.retrieval_service.get_candidate_contact_details(
        candidate_id, auth_context=auth_context
    )
    if contact is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found.")
    return contact


@app.get("/api/v1/jobs")
def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    services: ServiceContainer = Depends(get_services),
) -> Dict[str, Any]:
    jobs = services.job_service.list_jobs(limit=limit)
    return {"count": len(jobs), "jobs": jobs}


@app.get("/api/v1/jobs/{job_id}/compare")
def compare_job_candidates(
    job_id: str,
    run_id: Optional[str] = Query(default=None),
    services: ServiceContainer = Depends(get_services),
) -> Dict[str, Any]:
    try:
        return services.comparison_service.compare_candidates_for_job(job_id=job_id, run_id=run_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@app.get("/api/v1/analytics/summary")
def analytics_summary(
    services: ServiceContainer = Depends(get_services),
) -> Dict[str, Any]:
    return services.analytics_service.get_recruitment_summary()


_APPROVAL_WORDS = {"approve", "approved", "yes", "confirm", "confirmed", "proceed"}


@app.post("/api/v1/assistant/chat")
def assistant_chat(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Prompt is required.")
    try:
        from services.db_service import DatabaseService
        from services.ops import AuthContext
        from workflows.recruitment_operations.operations_workflow import RecruitmentOperationsWorkflow

        db = DatabaseService()
        user_email = str(payload.get("user_email") or "hr@company.com")
        auth_ctx = AuthContext(
            user_id=str(payload.get("user_email") or "hr_user"),
            email=user_email,
            role="HR_RECRUITER",
            is_authenticated=True,
        )
        workflow = RecruitmentOperationsWorkflow()

        existing_results = payload.get("existing_results")
        approval_ref = payload.get("approval_ref")
        approved_operation_id = payload.get("approved_operation_id")
        effective_prompt = prompt

        if prompt.lower().rstrip(".!") in _APPROVAL_WORDS and not approved_operation_id:
            pending = db.pop_pending_approval(user_email)
            if pending:
                effective_prompt = pending["user_question"]
                approved_operation_id = pending.get("operation_id")
                approval_ref = "hr_chat_approved"
                raw_results = pending.get("task_results")
                if isinstance(raw_results, dict):
                    from schemas.planner_schema import TaskExecutionResult
                    existing_results = {
                        k: (v if isinstance(v, TaskExecutionResult) else TaskExecutionResult(**v))
                        for k, v in raw_results.items()
                        if isinstance(v, (dict, TaskExecutionResult))
                    }

        result = workflow.run(
            effective_prompt,
            auth_context=auth_ctx,
            operation_id=approved_operation_id,
            existing_results=existing_results,
            approval_ref=approval_ref,
            approved_operation_id=approved_operation_id,
        )
        if result.get("final_status") == "PENDING_HUMAN_APPROVAL" and result.get("operation_id"):
            db.save_pending_approval(
                operation_id=result["operation_id"],
                user_email=user_email,
                user_question=effective_prompt,
                task_results=result.get("task_results") or {},
            )

        return {"status": "ok", "result": result}
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/v1/assistant/chat/stream")
def assistant_chat_stream(payload: Dict[str, Any]):
    import json as _json
    from fastapi.responses import StreamingResponse

    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Prompt is required.")

    def _event_generator():
        try:
            from services.db_service import DatabaseService
            from services.ops import AuthContext
            from workflows.recruitment_operations.operations_workflow import RecruitmentOperationsWorkflow

            db = DatabaseService()
            user_email = str(payload.get("user_email") or "hr@company.com")
            auth_ctx = AuthContext(
                user_id=str(payload.get("user_email") or "hr_user"),
                email=user_email,
                role="HR_RECRUITER",
                is_authenticated=True,
            )
            workflow = RecruitmentOperationsWorkflow()

            existing_results = payload.get("existing_results")
            approval_ref = payload.get("approval_ref")
            approved_operation_id = payload.get("approved_operation_id")
            effective_prompt = prompt

            if prompt.lower().rstrip(".!") in _APPROVAL_WORDS and not approved_operation_id:
                pending = db.pop_pending_approval(user_email)
                if pending:
                    effective_prompt = pending["user_question"]
                    approved_operation_id = pending.get("operation_id")
                    approval_ref = "hr_chat_approved"
                    raw_results = pending.get("task_results")
                    if isinstance(raw_results, dict):
                        from schemas.planner_schema import TaskExecutionResult
                        existing_results = {
                            k: (v if isinstance(v, TaskExecutionResult) else TaskExecutionResult(**v))
                            for k, v in raw_results.items()
                            if isinstance(v, (dict, TaskExecutionResult))
                        }

            yield f"data: {_json.dumps({'type': 'status', 'message': '🧠 Planning operation...'})}\n\n"
            yield f"data: {_json.dumps({'type': 'status', 'message': '⚙️ Executing tools & agents...'})}\n\n"

            result = workflow.run(
                effective_prompt,
                auth_context=auth_ctx,
                operation_id=approved_operation_id,
                existing_results=existing_results,
                approval_ref=approval_ref,
                approved_operation_id=approved_operation_id,
            )
            if result.get("final_status") == "PENDING_HUMAN_APPROVAL" and result.get("operation_id"):
                db.save_pending_approval(
                    operation_id=result["operation_id"],
                    user_email=user_email,
                    user_question=effective_prompt,
                    task_results=result.get("task_results") or {},
                )

            yield f"data: {_json.dumps({'type': 'result', 'result': result}, default=str)}\n\n"
        except Exception as exc:
            yield f"data: {_json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


_WHISPER_MODEL = None


def _get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        import av
        from faster_whisper import WhisperModel

        _orig_av_open = av.open

        def _patched_av_open(*args, **kwargs):
            kwargs.pop("metadata_errors", None)
            return _orig_av_open(*args, **kwargs)

        av.open = _patched_av_open
        _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


@app.post("/api/v1/assistant/transcribe")
async def transcribe_assistant_audio(file: UploadFile = File(...)) -> Dict[str, Any]:
    import os
    import tempfile

    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty audio file.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        model = _get_whisper_model()
        segments, info = model.transcribe(
            tmp_path,
            beam_size=1,
            task="translate",
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        return {
            "status": "ok",
            "text": text,
            "language": getattr(info, "language", "unknown"),
        }
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Transcription failed: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@app.post("/api/v1/resumes/screen")
async def screen_resumes(
    job_title: str = Form(...),
    job_description: str = Form(...),
    files: List[UploadFile] = File(...),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one resume file is required.")
    uploaded = []
    for f in files:
        content = await f.read()
        uploaded.append({"filename": f.filename, "size_bytes": len(content)})
    return {
        "status": "ok",
        "job_title": job_title,
        "files_received": uploaded,
        "message": f"Received {len(uploaded)} resume(s) for '{job_title}'.",
    }


@app.get("/api/v1/auth/login-url")
def get_cognito_login_url() -> Dict[str, Any]:
    import secrets
    from services.auth_service import AuthService

    auth = AuthService()
    if not auth.is_configured:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="AWS Cognito is not configured in backend/.env.",
        )
    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)
    code_verifier, code_challenge = auth.generate_pkce_pair()
    auth.register_oauth_flow(state=state, nonce=nonce, code_verifier=code_verifier)
    url = auth.build_authorize_url(state=state, nonce=nonce, code_challenge=code_challenge)
    return {"authorize_url": url}


@app.post("/api/v1/auth/callback")
def cognito_oauth_callback(payload: Dict[str, Any]) -> Dict[str, Any]:
    from services.auth_service import AuthService

    code = str(payload.get("code", "")).strip()
    state = str(payload.get("state", "")).strip()
    if not code or not state:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="code and state are required.")
    auth = AuthService()
    try:
        flow = auth.consume_oauth_flow(state=state)
        if not flow:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired OAuth state.")
        code_verifier, expected_nonce = flow
        user_ctx = auth.complete_oauth_callback(
            code=code,
            state=state,
            expected_state=state,
            code_verifier=code_verifier,
            expected_nonce=expected_nonce,
        )
        return {
            "status": "ok",
            "email": getattr(user_ctx, "email", None),
            "role": getattr(user_ctx, "role", None),
            "is_authenticated": getattr(user_ctx, "is_authenticated", False),
        }
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))


@app.get("/api/v1/pipeline/candidates")
def get_pipeline_candidates() -> Dict[str, Any]:
    from services.db_service import DatabaseService

    db = DatabaseService()
    candidates = db.list_pipeline_candidates()
    return {"status": "ok", "candidates": candidates}


@app.post("/api/v1/candidates/{candidate_id}/stage")
def update_candidate_pipeline_stage(candidate_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    from services.db_service import DatabaseService

    stage = str(payload.get("stage", "")).strip()
    valid_stages = {"New", "AI Shortlisted", "Interview Scheduled", "Feedback Pending", "Offer"}
    if stage not in valid_stages:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid stage. Must be one of {sorted(valid_stages)}")
    db = DatabaseService()
    updated = db.update_candidate_stage(candidate_id, stage)
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found.")
    return {"status": "ok", "candidate_id": candidate_id, "stage": stage}


def _compute_panelist_calendar_availability(email: Optional[str]) -> Optional[List[str]]:
    if not email:
        return None
    try:
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        from services.db_service import DatabaseService
        from services.google_calendar_service import GoogleCalendarService
        from services.google_oauth_service import GoogleOAuthService

        db = DatabaseService()
        oauth = GoogleOAuthService()
        cal = GoogleCalendarService(db_service=db, oauth_service=oauth, user_id=email)
        tz = ZoneInfo("Asia/Kolkata")
        now = datetime.now(tz)
        slots = [10, 11, 12, 14, 15, 16, 17]
        days_avail: List[str] = []
        for d in range(0, 3):
            day_dt = (now + timedelta(days=d)).replace(hour=0, minute=0, second=0, microsecond=0)
            day_start = day_dt.replace(hour=10).isoformat()
            day_end = day_dt.replace(hour=18).isoformat()
            res = cal.check_availability(day_start, day_end, "Asia/Kolkata", calendar_id=email)
            conflicts = res.conflicts or []
            row = []
            for hr in slots:
                slot_start = day_dt.replace(hour=hr)
                slot_end = slot_start + timedelta(hours=1)
                busy = any(
                    datetime.fromisoformat(c["start"].replace("Z", "+00:00")) < slot_end
                    and datetime.fromisoformat(c["end"].replace("Z", "+00:00")) > slot_start
                    for c in conflicts
                    if c.get("start") and c.get("end")
                )
                row.append("1" if busy else "0")
            days_avail.append("".join(row))
        return days_avail
    except Exception:
        return None


@app.get("/api/v1/panelists")
def list_panelists() -> Dict[str, Any]:
    from services.db_service import DatabaseService

    panelists = DatabaseService().list_panelists()
    for p in panelists:
        live = _compute_panelist_calendar_availability(p.get("email"))
        if live is not None:
            p["availability"] = live
    return {"status": "ok", "panelists": panelists}


@app.post("/api/v1/panelists")
def create_panelist(payload: Dict[str, Any]) -> Dict[str, Any]:
    from services.db_service import DatabaseService

    name = str(payload.get("name", "")).strip()
    role = str(payload.get("role", "")).strip()
    email = str(payload.get("email", "")).strip() or None
    if not name or not role:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="name and role are required.")
    panelist = DatabaseService().add_panelist(name=name, role=role, email=email)
    live = _compute_panelist_calendar_availability(email)
    if live is not None:
        panelist["availability"] = live
    return {"status": "ok", "panelist": panelist}


@app.get("/api/v1/interviews/scheduled")
def list_scheduled_interviews() -> Dict[str, Any]:
    from services.db_service import DatabaseService

    db = DatabaseService()
    interviews: List[Dict[str, Any]] = []
    with db.connection() as conn:
        rows = conn.execute(
            """
            SELECT p.*, c.full_name, c.email AS cand_email, c.source_filename AS cand_source,
                   e.overall_match_score
            FROM interview_proposals p
            LEFT JOIN candidates c ON c.candidate_id = p.candidate_id
            LEFT JOIN evaluations e ON e.evaluation_id = (
                SELECT e2.evaluation_id FROM evaluations e2
                WHERE e2.candidate_id = p.candidate_id
                ORDER BY e2.created_at DESC LIMIT 1
            )
            ORDER BY p.start_datetime ASC;
            """
        ).fetchall()
        for r in rows:
            d = dict(r)
            interviews.append({
                "id": d.get("proposal_id"),
                "candidate_id": d.get("candidate_id"),
                "candidate_name": d.get("full_name") or d.get("candidate_name") or "Candidate",
                "candidate_email": d.get("cand_email") or d.get("verified_candidate_email") or "",
                "candidate_role": d.get("current_role") or "Candidate",
                "match_score": d.get("overall_match_score") or 0,
                "source_filename": d.get("cand_source") or d.get("source_filename") or "",
                "panelist": d.get("interviewer_id") or "",
                "start_datetime": d.get("start_datetime") or "",
                "end_datetime": d.get("end_datetime") or "",
                "timezone": d.get("timezone") or "Asia/Kolkata",
                "meet_link": d.get("meet_link") or "",
                "status": d.get("status") or "SCHEDULED",
                "title": d.get("title") or "Interview",
            })
    return {"status": "ok", "interviews": interviews}


@app.post("/api/v1/interviews/schedule-bulk")
def schedule_bulk_interviews(payload: Dict[str, Any]) -> Dict[str, Any]:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    from services.db_service import DatabaseService
    from services.google_calendar_service import GoogleCalendarService
    from services.google_oauth_service import GoogleOAuthService

    candidate_ids = payload.get("candidate_ids") or []
    panelist_ids = payload.get("panelist_ids") or []
    slot = str(payload.get("slot", "")).strip()
    day = str(payload.get("day", "")).strip()
    if not candidate_ids or not panelist_ids or not slot:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="candidate_ids, panelist_ids, and slot are required.")

    db = DatabaseService()
    all_candidates = {str(c.get("candidate_id")): c for c in db.list_pipeline_candidates()}
    all_panelists = {str(p.get("panelist_id")): p for p in db.list_panelists()}
    panelist_emails = [
        str(all_panelists[str(pid)]["email"])
        for pid in panelist_ids
        if str(pid) in all_panelists and all_panelists[str(pid)].get("email")
    ]

    tz = ZoneInfo("Asia/Kolkata")
    now = datetime.now(tz)
    hour = int(slot.split(":")[0]) if ":" in slot else 10
    target_date = now.date()
    if day:
        for offset in range(0, 7):
            d = (now + timedelta(days=offset)).date()
            if f"{d.strftime('%a')} {d.day} {d.strftime('%b')}" == day:
                target_date = d
                break

    start_dt = datetime(target_date.year, target_date.month, target_date.day, hour, 0, tzinfo=tz)
    end_dt = start_dt + timedelta(hours=1)

    meet_links: List[str] = []
    calendar_created = False
    invites_sent = False
    error_detail: Optional[str] = None
    oauth = GoogleOAuthService()
    primary_user = panelist_emails[0] if panelist_emails else None

    for cid in candidate_ids:
        cand = all_candidates.get(str(cid), {})
        cand_name = str(cand.get("full_name") or cand.get("name") or "Candidate")
        cand_email = cand.get("email")
        if primary_user:
            try:
                cal = GoogleCalendarService(db_service=db, oauth_service=oauth, user_id=primary_user)
                attendees = list(panelist_emails)
                if cand_email:
                    attendees.append(str(cand_email))
                import uuid as _uuid
                op_id = f"op_{cid}_{_uuid.uuid4().hex[:8]}"
                proposal = cal.prepare_interview_proposal(
                    candidate_id=str(cid),
                    candidate_name=cand_name,
                    verified_candidate_email=str(cand_email or primary_user),
                    source_filename=str(cand.get("source_filename") or "resume.pdf"),
                    source_page=1,
                    interviewer_id=primary_user,
                    start_datetime=start_dt.isoformat(),
                    duration_minutes=60,
                    timezone="Asia/Kolkata",
                    calendar_id="primary",
                    title=f"Hireloop Interview: {cand_name}",
                    operation_id=op_id,
                )
                ev = cal.create_interview_event(
                    proposal_id=proposal.proposal_id,
                    approval_ref="hr_schedule_bulk_approved",
                    operation_id=op_id,
                    interviewer_id=primary_user,
                )
                ev_status = getattr(ev, "status", None)
                ev_error = getattr(ev, "error", None)
                ev_meet = getattr(ev, "meet_link", None)
                if ev_status == "CREATED" or ev_meet:
                    calendar_created = True
                    invites_sent = len(attendees) > 0
                    if ev_meet:
                        meet_links.append(ev_meet)
                    try:
                        from services.email_service import EmailService
                        for p_email in panelist_emails:
                            EmailService._send_via_smtp(
                                recipient=p_email,
                                subject=f"Interview Scheduled: {cand_name} ({day} at {slot} IST)",
                                body=(
                                    f"Hi,\n\nYou have been scheduled as an interview panelist for {cand_name}.\n"
                                    f"Date & Time: {day} at {slot} IST\n"
                                    f"Google Meet Link: {ev_meet or 'See Google Calendar invite'}\n\n"
                                    f"Best regards,\nHireloop"
                                ),
                            )
                    except Exception:
                        pass
                else:
                    error_detail = ev_error or f"Calendar event status: {ev_status}"
            except Exception as exc:
                error_detail = str(exc)
        db.update_candidate_stage(str(cid), "Interview Scheduled")

    if calendar_created and invites_sent:
        msg = "Calendar event & Google Meet created, and invitations sent."
    elif calendar_created:
        msg = "Google Meet created, but no attendee emails were available to send invites."
    elif error_detail:
        msg = f"Candidate stage updated, but Google Calendar/Meet creation failed: {error_detail}"
    else:
        msg = "Candidate stage updated. Connect panelist Google Calendar to send Meet invites."

    return {
        "status": "ok",
        "scheduled_count": len(candidate_ids),
        "slot": slot,
        "day": day,
        "calendar_created": calendar_created,
        "invites_sent": invites_sent,
        "meet_link": meet_links[0] if meet_links else None,
        "message": msg,
    }


@app.get("/api/v1/auth/logout-url")
def get_cognito_logout_url() -> Dict[str, Any]:
    from services.auth_service import AuthService

    auth = AuthService()
    return {"logout_url": auth.build_logout_url()}

