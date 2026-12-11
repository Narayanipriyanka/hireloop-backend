"""
Email Service (Phase 4.8) using Gmail REST API v1 via httpx.
Reuses verified Calendar event + Meet link from Phase 4.7, requires explicit
HR approval, enforces operation_id idempotency, and verifies provider message ID.
Never stores OAuth tokens in SQLite or logs.
"""
import base64
from datetime import datetime, timezone as dt_timezone
from email.message import EmailMessage
import json
import smtplib
import os
from typing import Optional
import uuid

import httpx

from schemas.email_schema import EmailInvitationDraft, EmailSendResult
from services.db_service import DatabaseService


class EmailService:
    GMAIL_SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"

    def __init__(
        self,
        db_service: DatabaseService,
        http_client: Optional[httpx.Client] = None,
        access_token: Optional[str] = None,
        oauth_service: Optional[Any] = None,
        user_id: Optional[str] = None,
    ):
        self.db = db_service
        self._http = http_client
        self._explicit_access_token = access_token
        self._access_token = access_token or os.getenv("GOOGLE_OAUTH_ACCESS_TOKEN")
        self._oauth_service = oauth_service
        self._user_id = user_id

    def _client(self) -> httpx.Client:
        return self._http or httpx.Client(timeout=15.0)

    def _headers(self) -> dict:
        token = self._explicit_access_token
        if not token and self._user_id:
            from services.google_oauth_service import GoogleOAuthService
            oauth = self._oauth_service or GoogleOAuthService()
            token = oauth.get_valid_access_token(self._user_id, http_client=self._http)
        if not token:
            token = self._access_token
        if not token:
            raise PermissionError("Google OAuth access token is not configured for email delivery.")
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def draft_interview_invitation(
        self,
        proposal_id: str,
        verified_email: str,
        source_filename: str,
        source_page: Optional[int],
        operation_id: Optional[str] = None,
    ) -> EmailInvitationDraft:
        with self.db.connection() as conn:
            prop = conn.execute(
                "SELECT * FROM interview_proposals WHERE proposal_id = ?;",
                (proposal_id,),
            ).fetchone()
            if prop is None:
                raise ValueError(f"Interview proposal '{proposal_id}' not found.")
            if prop["status"] != "CREATED" or not prop["calendar_event_id"] or not prop["meet_link"]:
                raise ValueError("Calendar event and Google Meet link must be created before drafting email.")

        op_id = operation_id or str(uuid.uuid4())
        inv_id = str(uuid.uuid4())
        subject = f"Interview Invitation: {prop['title']}"
        body = (
            f"Hello {prop['candidate_name']},\n\n"
            f"You are invited to an interview ({prop['title']}).\n"
            f"Date/Time: {prop['start_datetime']} ({prop['timezone']})\n"
            f"Duration: {prop['duration_minutes']} minutes\n"
            f"Google Meet Link: {prop['meet_link']}\n\n"
            f"Best regards,\nRecruitment Team"
        )
        now_iso = datetime.now(dt_timezone.utc).isoformat()

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO email_invitations (
                    invitation_id, operation_id, proposal_id, calendar_event_id,
                    candidate_id, recipient_email, source_filename, source_page,
                    subject, body, meet_link, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    inv_id, op_id, proposal_id, prop["calendar_event_id"],
                    prop["candidate_id"], verified_email, source_filename, source_page,
                    subject, body, prop["meet_link"], "PENDING_HUMAN_APPROVAL", now_iso, now_iso,
                ),
            )
            conn.execute(
                "INSERT INTO audit_logs (event_type, entity_id, details_json, created_at) VALUES (?, ?, ?, ?);",
                ("EMAIL_INVITATION_DRAFTED", inv_id, json.dumps({"proposal_id": proposal_id, "operation_id": op_id}), now_iso),
            )

        return EmailInvitationDraft(
            invitation_id=inv_id,
            operation_id=op_id,
            proposal_id=proposal_id,
            calendar_event_id=prop["calendar_event_id"],
            candidate_id=prop["candidate_id"],
            recipient_email=verified_email,
            source_filename=source_filename,
            source_page=source_page,
            subject=subject,
            body=body,
            meet_link=prop["meet_link"],
            status="PENDING_HUMAN_APPROVAL",
        )

    def send_interview_invitation(
        self,
        invitation_id: str,
        approval_ref: str,
        operation_id: str,
        sender_id: str,
    ) -> EmailSendResult:
        if not approval_ref or not approval_ref.strip():
            raise ValueError("Explicit HR approval_ref is required before sending email.")

        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM email_invitations WHERE invitation_id = ?;",
                (invitation_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Email invitation '{invitation_id}' not found.")

            if row["status"] == "SENT" and row["operation_id"] == operation_id:
                return EmailSendResult(
                    invitation_id=invitation_id,
                    operation_id=operation_id,
                    status="SENT",
                    provider_message_id=row["provider_message_id"],
                    recipient_email=row["recipient_email"],
                )

            if row["status"] != "PENDING_HUMAN_APPROVAL":
                raise ValueError(f"Invitation '{invitation_id}' is not awaiting approval (status={row['status']}).")

        msg = EmailMessage()
        msg["To"] = row["recipient_email"]
        msg["Subject"] = row["subject"]
        msg.set_content(row["body"])
        raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

        now_iso = datetime.now(dt_timezone.utc).isoformat()
        try:
            if self._use_smtp():
                msg_id = self._send_via_smtp(
                    recipient=row["recipient_email"],
                    subject=row["subject"],
                    body=row["body"],
                )
            else:
                resp = self._client().post(
                    self.GMAIL_SEND_URL,
                    headers=self._headers(),
                    json={"raw": raw_b64},
                )
                resp.raise_for_status()
                data = resp.json()
                msg_id = data.get("id")
                if not msg_id:
                    raise ValueError("Email provider did not return a verified message ID.")

            with self.db.connection() as conn:
                conn.execute(
                    """
                    UPDATE email_invitations
                    SET status = 'SENT', approval_ref = ?, provider_message_id = ?, updated_at = ?
                    WHERE invitation_id = ?;
                    """,
                    (approval_ref, msg_id, now_iso, invitation_id),
                )
                conn.execute(
                    "INSERT INTO audit_logs (event_type, entity_id, details_json, created_at) VALUES (?, ?, ?, ?);",
                    ("EMAIL_INVITATION_SENT", invitation_id, json.dumps({"provider_message_id": msg_id, "sender_id": sender_id}), now_iso),
                )
            return EmailSendResult(
                invitation_id=invitation_id,
                operation_id=operation_id,
                status="SENT",
                provider_message_id=msg_id,
                recipient_email=row["recipient_email"],
            )
        except Exception as exc:
            with self.db.connection() as conn:
                conn.execute(
                    "UPDATE email_invitations SET status = 'FAILED', error_detail = ?, updated_at = ? WHERE invitation_id = ?;",
                    (str(exc), now_iso, invitation_id),
                )
            return EmailSendResult(
                invitation_id=invitation_id,
                operation_id=operation_id,
                status="FAILED",
                error=f"Email delivery failed: {exc}",
            )

    def _use_smtp(self) -> bool:
        if self._http is not None or self._explicit_access_token:
            return False
        provider = (os.getenv("EMAIL_PROVIDER") or "").strip().lower()
        if provider == "smtp":
            return True
        return bool(
            os.getenv("MAIL_HOST")
            and os.getenv("MAIL_USER")
            and os.getenv("MAIL_PASSWORD")
        )

    @staticmethod
    def _send_via_smtp(recipient: str, subject: str, body: str) -> str:
        host = os.getenv("MAIL_HOST", "").strip()
        port = int(os.getenv("MAIL_PORT", "587"))
        secure = (os.getenv("MAIL_SECURE") or "false").strip().lower() in {"true", "1", "yes", "ssl"}
        user = os.getenv("MAIL_USER", "").strip()
        password = os.getenv("MAIL_PASSWORD", "").strip()
        if not host or not user or not password:
            raise PermissionError("SMTP credentials (MAIL_HOST, MAIL_USER, MAIL_PASSWORD) are not configured.")

        msg = EmailMessage()
        msg["From"] = user
        msg["To"] = recipient
        msg["Subject"] = subject
        msg_id = f"<{uuid.uuid4()}@{host}>"
        msg["Message-ID"] = msg_id
        msg.set_content(body)

        if secure or port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=15) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(user, password)
                server.send_message(msg)
        return msg_id

    def get_email_status(self, invitation_id: str) -> Optional[EmailSendResult]:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM email_invitations WHERE invitation_id = ?;",
                (invitation_id,),
            ).fetchone()
            if row is None:
                return None
            return EmailSendResult(
                invitation_id=row["invitation_id"],
                operation_id=row["operation_id"],
                status=row["status"],
                provider_message_id=row["provider_message_id"],
                recipient_email=row["recipient_email"],
                error=row["error_detail"],
            )

