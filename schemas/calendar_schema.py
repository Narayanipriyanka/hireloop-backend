"""
Pydantic schemas for Phase 4.7: Google Calendar & Google Meet MCP Integration.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AvailabilityResponse(BaseModel):
    available: bool
    calendar_id: str
    start_datetime: str
    end_datetime: str
    timezone: str
    conflicts: List[Dict[str, str]] = Field(default_factory=list)
    error: Optional[str] = None


class InterviewProposal(BaseModel):
    proposal_id: str
    operation_id: str
    candidate_id: str
    candidate_name: str
    verified_candidate_email: str
    source_filename: str
    source_page: Optional[int] = None
    interviewer_id: str
    calendar_id: str = "primary"
    start_datetime: str
    end_datetime: str
    duration_minutes: int = Field(ge=15, le=240)
    timezone: str
    title: str
    status: str = "PENDING_HUMAN_APPROVAL"


class InterviewEventResult(BaseModel):
    proposal_id: str
    operation_id: str
    status: str
    event_id: Optional[str] = None
    event_url: Optional[str] = None
    meet_link: Optional[str] = None
    start_datetime: Optional[str] = None
    end_datetime: Optional[str] = None
    attendee_email: Optional[str] = None
    error: Optional[str] = None


class CalendarEventStatus(BaseModel):
    exists: bool
    event_id: str
    calendar_id: str = "primary"
    status: Optional[str] = None
    start_datetime: Optional[str] = None
    end_datetime: Optional[str] = None
    meet_link: Optional[str] = None
    conference_ready: bool = False
    error: Optional[str] = None

