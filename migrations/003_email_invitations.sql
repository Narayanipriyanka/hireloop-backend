-- 003_email_invitations.sql
-- Phase 4.8: Email invitation drafts, HITL approval, and delivery verification.
-- Never stores OAuth tokens or SMTP passwords.

CREATE TABLE IF NOT EXISTS email_invitations (
    invitation_id TEXT PRIMARY KEY,
    operation_id TEXT NOT NULL UNIQUE,
    proposal_id TEXT NOT NULL,
    calendar_event_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    recipient_email TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_page INTEGER,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    meet_link TEXT NOT NULL,
    status TEXT NOT NULL,
    approval_ref TEXT,
    provider_message_id TEXT,
    error_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_email_invitations_proposal_id ON email_invitations(proposal_id);
CREATE INDEX IF NOT EXISTS idx_email_invitations_operation_id ON email_invitations(operation_id);

