"""
Pydantic schemas for Phase 4.8: Email MCP Server.
"""
from typing import Optional
from pydantic import BaseModel


class EmailInvitationDraft(BaseModel):
    invitation_id: str
    operation_id: str
    proposal_id: str
    calendar_event_id: str
    candidate_id: str
    recipient_email: str
    source_filename: str
    source_page: Optional[int] = None
    subject: str
    body: str
    meet_link: str
    status: str = "PENDING_HUMAN_APPROVAL"


class EmailSendResult(BaseModel):
    invitation_id: str
    operation_id: str
    status: str
    provider_message_id: Optional[str] = None
    recipient_email: Optional[str] = None
    error: Optional[str] = None

