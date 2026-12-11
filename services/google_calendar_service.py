"""
Google Calendar & Google Meet Service (Phase 4.7).
Uses official Google Calendar REST API v3 via httpx with injectable transport/client
for deterministic unit testing, strict timezone/datetime validation, HITL approval
persistence in SQLite, and idempotency protection.
Never stores OAuth tokens in SQLite or logs.
"""
from datetime import datetime, timedelta, timezone as dt_timezone
import json
import os
from typing import Any, Dict, List, Optional
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from schemas.calendar_schema import (
    AvailabilityResponse,
    CalendarEventStatus,
    InterviewEventResult,
    InterviewProposal,
)
from services.db_service import DatabaseService


class GoogleCalendarService:
    CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"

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

    @staticmethod
    def validate_datetime_and_tz(dt_str: str, tz_str: str) -> datetime:
        try:
            ZoneInfo(tz_str)
        except (ZoneInfoNotFoundError, Exception) as exc:
            raise ValueError(f"Invalid timezone '{tz_str}': {exc}")
        try:
            return datetime.fromisoformat(dt_str)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO datetime '{dt_str}': {exc}")

    def _headers(self) -> Dict[str, str]:
        token = self._explicit_access_token
        if not token and self._user_id:
            from services.google_oauth_service import GoogleOAuthService
            oauth = self._oauth_service or GoogleOAuthService()
            token = oauth.get_valid_access_token(self._user_id, http_client=self._http)
        if not token:
            token = self._access_token
        if not token:
            raise PermissionError("Google OAuth access token is not configured.")
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def _client(self) -> httpx.Client:
        return self._http or httpx.Client(timeout=15.0)

    def check_availability(
        self,
        start_datetime: str,
        end_datetime: str,
        timezone: str,
        calendar_id: str = "primary",
    ) -> AvailabilityResponse:
        self.validate_datetime_and_tz(start_datetime, timezone)
        self.validate_datetime_and_tz(end_datetime, timezone)

        payload = {
            "timeMin": start_datetime,
            "timeMax": end_datetime,
            "timeZone": timezone,
            "items": [{"id": calendar_id}],
        }
        try:
            resp = self._client().post(
                f"{self.CALENDAR_API_BASE}/freeBusy",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            busy = data.get("calendars", {}).get(calendar_id, {}).get("busy", [])
            conflicts = [{"start": b["start"], "end": b["end"]} for b in busy]
            conflict_names: List[str] = []
            if conflicts:
                try:
                    ev_res = self.get_events(start_datetime, end_datetime, calendar_id=calendar_id)
                    events = ev_res.get("events", []) if isinstance(ev_res, dict) else []
                    for ev in events:
                        name = ev.get("summary") or "Untitled meeting"
                        conflict_names.append(name)
                    for idx, c in enumerate(conflicts):
                        if idx < len(events):
                            c["summary"] = events[idx].get("summary") or "Untitled meeting"
                except Exception:
                    pass
            error_msg = None
            if conflicts:
                names_str = ", ".join(conflict_names) if conflict_names else "existing calendar event"
                error_msg = f"Calendar slot conflict with: {names_str}"
            return AvailabilityResponse(
                available=len(conflicts) == 0,
                calendar_id=calendar_id,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                timezone=timezone,
                conflicts=conflicts,
                error=error_msg,
            )
        except Exception as exc:
            return AvailabilityResponse(
                available=False,
                calendar_id=calendar_id,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                timezone=timezone,
                conflicts=[],
                error=f"Calendar availability check failed: {exc}",
            )

    def get_events(
        self,
        start_datetime: str,
        end_datetime: str,
        calendar_id: str = "primary",
    ) -> Dict[str, Any]:
        try:
            resp = self._client().get(
                f"{self.CALENDAR_API_BASE}/calendars/{calendar_id}/events",
                headers=self._headers(),
                params={"timeMin": start_datetime, "timeMax": end_datetime, "singleEvents": "true"},
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])
            # Return minimal scheduling info only (no private descriptions/unrelated attendees)
            minimal = [
                {
                    "id": it.get("id"),
                    "summary": it.get("summary", "Busy"),
                    "start": it.get("start"),
                    "end": it.get("end"),
                }
                for it in items
            ]
            return {"count": len(minimal), "events": minimal}
        except Exception as exc:
            return {"count": 0, "events": [], "error": f"Failed to retrieve calendar events: {exc}"}

    def prepare_interview_proposal(
        self,
        candidate_id: str,
        candidate_name: str,
        verified_candidate_email: str,
        source_filename: str,
        source_page: Optional[int],
        interviewer_id: str,
        start_datetime: str,
        duration_minutes: int,
        timezone: str,
        calendar_id: str = "primary",
        title: Optional[str] = None,
        operation_id: Optional[str] = None,
    ) -> InterviewProposal:
        start_dt = self.validate_datetime_and_tz(start_datetime, timezone)
        end_dt = start_dt + timedelta(minutes=duration_minutes)
        end_str = end_dt.isoformat()

        avail = self.check_availability(start_datetime, end_str, timezone, calendar_id=calendar_id)
        if not avail.available:
            raise ValueError(avail.error or f"Requested slot is unavailable (conflicts: {avail.conflicts}).")

        op_id = operation_id or str(uuid.uuid4())
        prop_id = str(uuid.uuid4())
        now_iso = datetime.now(dt_timezone.utc).isoformat()
        eff_title = title or f"Interview: {candidate_name}"

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO interview_proposals (
                    proposal_id, operation_id, candidate_id, candidate_name,
                    verified_email, source_filename, source_page, interviewer_id,
                    calendar_id, start_datetime, end_datetime, duration_minutes,
                    timezone, title, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    prop_id, op_id, candidate_id, candidate_name,
                    verified_candidate_email, source_filename, source_page, interviewer_id,
                    calendar_id, start_datetime, end_str, duration_minutes,
                    timezone, eff_title, "PENDING_HUMAN_APPROVAL", now_iso, now_iso,
                ),
            )
            conn.execute(
                "INSERT INTO audit_logs (event_type, entity_id, details_json, created_at) VALUES (?, ?, ?, ?);",
                ("INTERVIEW_PROPOSAL_CREATED", prop_id, json.dumps({"candidate_id": candidate_id, "operation_id": op_id}), now_iso),
            )

        return InterviewProposal(
            proposal_id=prop_id,
            operation_id=op_id,
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            verified_candidate_email=verified_candidate_email,
            source_filename=source_filename,
            source_page=source_page,
            interviewer_id=interviewer_id,
            calendar_id=calendar_id,
            start_datetime=start_datetime,
            end_datetime=end_str,
            duration_minutes=duration_minutes,
            timezone=timezone,
            title=eff_title,
            status="PENDING_HUMAN_APPROVAL",
        )

    def create_interview_event(
        self,
        proposal_id: str,
        approval_ref: str,
        operation_id: str,
        interviewer_id: str,
    ) -> InterviewEventResult:
        if not approval_ref or not approval_ref.strip():
            raise ValueError("Explicit HR approval_ref is required before creating a calendar event.")

        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM interview_proposals WHERE proposal_id = ?;",
                (proposal_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Interview proposal '{proposal_id}' not found.")

            if row["status"] == "CREATED" and row["operation_id"] == operation_id:
                return InterviewEventResult(
                    proposal_id=proposal_id,
                    operation_id=operation_id,
                    status="CREATED",
                    event_id=row["calendar_event_id"],
                    event_url=row["event_url"],
                    meet_link=row["meet_link"],
                    start_datetime=row["start_datetime"],
                    end_datetime=row["end_datetime"],
                    attendee_email=row["verified_email"],
                )

            if row["status"] != "PENDING_HUMAN_APPROVAL":
                raise ValueError(f"Proposal '{proposal_id}' is not awaiting approval (status={row['status']}).")

        # Recheck availability immediately before creation
        avail = self.check_availability(
            row["start_datetime"], row["end_datetime"], row["timezone"], calendar_id=row["calendar_id"]
        )
        if not avail.available:
            raise ValueError(avail.error or "Slot is no longer available.")

        event_payload = {
            "summary": row["title"],
            "start": {"dateTime": row["start_datetime"], "timeZone": row["timezone"]},
            "end": {"dateTime": row["end_datetime"], "timeZone": row["timezone"]},
            "attendees": [{"email": row["verified_email"]}],
            "conferenceData": {
                "createRequest": {
                    "requestId": operation_id,
                    "conferenceSolutionKey": {"type": "hangoutsMeet"},
                }
            },
        }
        now_iso = datetime.now(dt_timezone.utc).isoformat()
        try:
            resp = self._client().post(
                f"{self.CALENDAR_API_BASE}/calendars/{row['calendar_id']}/events",
                headers=self._headers(),
                params={"conferenceDataVersion": 1, "sendUpdates": "all"},
                json=event_payload,
            )
            resp.raise_for_status()
            ev = resp.json()
            event_id = ev.get("id")
            event_url = ev.get("htmlLink")
            meet_link = ev.get("hangoutLink") or next(
                (ep.get("uri") for ep in ev.get("conferenceData", {}).get("entryPoints", []) if ep.get("entryPointType") == "video"),
                None,
            )
            with self.db.connection() as conn:
                conn.execute(
                    """
                    UPDATE interview_proposals
                    SET status = 'CREATED', approval_ref = ?, calendar_event_id = ?,
                        event_url = ?, meet_link = ?, updated_at = ?
                    WHERE proposal_id = ?;
                    """,
                    (approval_ref, event_id, event_url, meet_link, now_iso, proposal_id),
                )
                conn.execute(
                    "INSERT INTO audit_logs (event_type, entity_id, details_json, created_at) VALUES (?, ?, ?, ?);",
                    ("INTERVIEW_EVENT_CREATED", proposal_id, json.dumps({"event_id": event_id, "interviewer_id": interviewer_id}), now_iso),
                )
            return InterviewEventResult(
                proposal_id=proposal_id,
                operation_id=operation_id,
                status="CREATED",
                event_id=event_id,
                event_url=event_url,
                meet_link=meet_link,
                start_datetime=row["start_datetime"],
                end_datetime=row["end_datetime"],
                attendee_email=row["verified_email"],
            )
        except Exception as exc:
            with self.db.connection() as conn:
                conn.execute(
                    "UPDATE interview_proposals SET status = 'FAILED', error_detail = ?, updated_at = ? WHERE proposal_id = ?;",
                    (str(exc), now_iso, proposal_id),
                )
            return InterviewEventResult(
                proposal_id=proposal_id,
                operation_id=operation_id,
                status="FAILED",
                error=f"Google Calendar event creation failed: {exc}",
            )

    def get_event_status(self, event_id: str, calendar_id: str = "primary") -> CalendarEventStatus:
        try:
            resp = self._client().get(
                f"{self.CALENDAR_API_BASE}/calendars/{calendar_id}/events/{event_id}",
                headers=self._headers(),
            )
            resp.raise_for_status()
            ev = resp.json()
            meet_link = ev.get("hangoutLink") or next(
                (ep.get("uri") for ep in ev.get("conferenceData", {}).get("entryPoints", []) if ep.get("entryPointType") == "video"),
                None,
            )
            return CalendarEventStatus(
                exists=True,
                event_id=event_id,
                calendar_id=calendar_id,
                status=ev.get("status"),
                start_datetime=ev.get("start", {}).get("dateTime"),
                end_datetime=ev.get("end", {}).get("dateTime"),
                meet_link=meet_link,
                conference_ready=bool(meet_link),
            )
        except Exception as exc:
            return CalendarEventStatus(
                exists=False,
                event_id=event_id,
                calendar_id=calendar_id,
                error=f"Failed to verify event status: {exc}",
            )

