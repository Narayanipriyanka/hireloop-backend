from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import json
import os
import smtplib
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.db_service import DatabaseService

router = APIRouter(prefix="/api/v1/feedback", tags=["feedback"])


def _ensure_feedback_table(db: DatabaseService) -> None:
    with db._connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_feedback_forms (
                id TEXT PRIMARY KEY,
                interview_id TEXT,
                candidate_id TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                role TEXT,
                panelist_name TEXT NOT NULL,
                panelist_email TEXT NOT NULL,
                hr_email TEXT NOT NULL,
                token TEXT UNIQUE NOT NULL,
                technical_rating INTEGER,
                communication_rating INTEGER,
                problem_solving_rating INTEGER,
                remarks TEXT,
                decision TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                submitted_at TEXT,
                reminder_sent_at TEXT
            )
            """
        )
        conn.commit()


def _send_smtp_email(to_email: str, subject: str, body: str) -> bool:
    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    sender = os.getenv("SMTP_FROM", user or "noreply@hireloop.local").strip()

    if not host or not to_email:
        return False

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            server.starttls()
            if user and password:
                server.login(user, password)
            server.send_message(msg)
        return True
    except Exception:
        return False


def _post_webhook(url: str, text: str) -> bool:
    if not url:
        return False
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


class SendFeedbackRequest(BaseModel):
    interview_id: Optional[str] = ""
    candidate_id: str
    candidate_name: str
    role: Optional[str] = "Candidate"
    panelist_name: str
    panelist_email: str
    hr_email: str = "hr@hireloop.local"
    app_base_url: Optional[str] = "http://localhost:5173"


class SubmitFeedbackRequest(BaseModel):
    technical_rating: int = Field(..., ge=1, le=5)
    communication_rating: int = Field(..., ge=1, le=5)
    problem_solving_rating: int = Field(..., ge=1, le=5)
    remarks: str = ""
    decision: str = Field(..., pattern="^(strong_hire|hire|hold|no_hire)$")


@router.post("/send")
def send_feedback_form(payload: SendFeedbackRequest) -> Dict[str, Any]:
    db = DatabaseService()
    _ensure_feedback_table(db)

    form_id = str(uuid.uuid4())
    token = uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    form_url = f"{(payload.app_base_url or 'http://localhost:5173').rstrip('/')}/?feedback_token={token}"

    with db._connect() as conn:
        conn.execute(
            """
            INSERT INTO interview_feedback_forms (
                id, interview_id, candidate_id, candidate_name, role,
                panelist_name, panelist_email, hr_email, token, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                form_id,
                payload.interview_id or "",
                payload.candidate_id,
                payload.candidate_name,
                payload.role or "Candidate",
                payload.panelist_name,
                payload.panelist_email,
                payload.hr_email,
                token,
                now,
            ),
        )
        conn.commit()

    email_sent = _send_smtp_email(
        to_email=payload.panelist_email,
        subject=f"Interview Feedback Request: {payload.candidate_name} ({payload.role})",
        body=(
            f"Hi {payload.panelist_name},\n\n"
            f"Please submit your interview feedback for {payload.candidate_name} ({payload.role}).\n"
            f"Open the feedback form here:\n{form_url}\n\n"
            f"Thank you,\nHireloop"
        ),
    )

    return {
        "status": "sent",
        "id": form_id,
        "token": token,
        "form_url": form_url,
        "email_sent": email_sent,
    }


@router.get("/form/{token}")
def get_feedback_form(token: str) -> Dict[str, Any]:
    db = DatabaseService()
    _ensure_feedback_table(db)
    with db._connect() as conn:
        row = conn.execute(
            "SELECT * FROM interview_feedback_forms WHERE token = ?",
            (token,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Feedback form not found.")
    return dict(row)


@router.post("/submit/{token}")
def submit_feedback_form(token: str, payload: SubmitFeedbackRequest) -> Dict[str, Any]:
    db = DatabaseService()
    _ensure_feedback_table(db)
    now = datetime.now(timezone.utc).isoformat()

    with db._connect() as conn:
        row = conn.execute(
            "SELECT * FROM interview_feedback_forms WHERE token = ?",
            (token,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Feedback form not found.")

        conn.execute(
            """
            UPDATE interview_feedback_forms
            SET technical_rating = ?,
                communication_rating = ?,
                problem_solving_rating = ?,
                remarks = ?,
                decision = ?,
                status = 'submitted',
                submitted_at = ?
            WHERE token = ?
            """,
            (
                payload.technical_rating,
                payload.communication_rating,
                payload.problem_solving_rating,
                payload.remarks.strip(),
                payload.decision,
                now,
                token,
            ),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM interview_feedback_forms WHERE token = ?",
            (token,),
        ).fetchone()

    record = dict(updated)
    hr_notified = _send_smtp_email(
        to_email=record["hr_email"],
        subject=f"Feedback Submitted: {record['candidate_name']} by {record['panelist_name']}",
        body=(
            f"Panelist {record['panelist_name']} ({record['panelist_email']}) submitted feedback for {record['candidate_name']}.\n\n"
            f"Technical: {record['technical_rating']}/5\n"
            f"Communication: {record['communication_rating']}/5\n"
            f"Problem Solving: {record['problem_solving_rating']}/5\n"
            f"Decision: {record['decision']}\n"
            f"Remarks: {record['remarks'] or 'None'}\n\n"
            f"Review it in Hireloop -> Review Forms."
        ),
    )

    return {"status": "submitted", "form": record, "hr_notified": hr_notified}


@router.get("/list")
def list_feedback_forms() -> Dict[str, Any]:
    db = DatabaseService()
    _ensure_feedback_table(db)
    with db._connect() as conn:
        rows = conn.execute(
            "SELECT * FROM interview_feedback_forms ORDER BY created_at DESC"
        ).fetchall()
    return {"forms": [dict(r) for r in rows]}


@router.post("/remind-pending")
def remind_pending_feedback(force_all: bool = False) -> Dict[str, Any]:
    db = DatabaseService()
    _ensure_feedback_table(db)
    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(hours=24)).isoformat()

    with db._connect() as conn:
        if force_all:
            rows = conn.execute(
                "SELECT * FROM interview_feedback_forms WHERE status = 'pending'"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM interview_feedback_forms WHERE status = 'pending' AND created_at <= ?",
                (cutoff,),
            ).fetchall()

        slack_url = os.getenv("SLACK_WEBHOOK_URL", "").strip()
        teams_url = os.getenv("TEAMS_WEBHOOK_URL", "").strip()
        reminded: List[str] = []

        for r in rows:
            rec = dict(r)
            msg = (
                f"Reminder: Interview feedback for {rec['candidate_name']} ({rec['role']}) "
                f"is still pending from {rec['panelist_name']} ({rec['panelist_email']})."
            )
            _post_webhook(slack_url, msg)
            _post_webhook(teams_url, msg)
            _send_smtp_email(
                to_email=rec["panelist_email"],
                subject=f"Reminder: Pending Interview Feedback for {rec['candidate_name']}",
                body=msg,
            )
            conn.execute(
                "UPDATE interview_feedback_forms SET reminder_sent_at = ? WHERE id = ?",
                (now.isoformat(), rec["id"]),
            )
            reminded.append(rec["id"])
        conn.commit()

    return {"status": "ok", "reminded_count": len(reminded), "reminded_ids": reminded}


@router.post("/ai-summary/{candidate_id}")
def generate_panel_ai_summary(candidate_id: str) -> Dict[str, Any]:
    db = DatabaseService()
    _ensure_feedback_table(db)
    with db._connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM interview_feedback_forms
            WHERE candidate_id = ? AND status = 'submitted'
            ORDER BY submitted_at DESC
            """,
            (candidate_id,),
        ).fetchall()

    forms = [dict(r) for r in rows]
    if not forms:
        return {
            "candidate_id": candidate_id,
            "summary": "No submitted panelist feedback forms found for this candidate yet.",
            "average_rating": None,
            "panel_count": 0,
        }

    avg_tech = round(sum(f["technical_rating"] or 0 for f in forms) / len(forms), 1)
    avg_comm = round(sum(f["communication_rating"] or 0 for f in forms) / len(forms), 1)
    avg_ps = round(sum(f["problem_solving_rating"] or 0 for f in forms) / len(forms), 1)
    overall = round((avg_tech + avg_comm + avg_ps) / 3, 1)
    decisions = [f["decision"] for f in forms if f.get("decision")]
    notes = [f"{f['panelist_name']}: {f['remarks']}" for f in forms if f.get("remarks")]

    summary = (
        f"Panel Summary ({len(forms)} review{'s' if len(forms) > 1 else ''}) — "
        f"Overall {overall}/5 (Technical {avg_tech}/5, Communication {avg_comm}/5, Problem Solving {avg_ps}/5). "
        f"Decisions: {', '.join(decisions) or 'N/A'}. "
        + (f"Notes: {' | '.join(notes)}" if notes else "No additional remarks.")
    )
    return {
        "candidate_id": candidate_id,
        "summary": summary,
        "average_rating": overall,
        "panel_count": len(forms),
    }
