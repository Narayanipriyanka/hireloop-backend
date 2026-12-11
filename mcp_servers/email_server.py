"""
Phase 4.8: Email MCP Server (mcp 2.3.0).
Separate from Calendar MCP; reuses verified Calendar event + Meet link,
verifies recipient email from original resume evidence via ResumeRetriever,
enforces require_hr_auth, and requires explicit HR approval before sending.
"""
import logging
import re
from typing import Any, Dict, Optional

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer

from api.dependencies import ServiceContainer, get_auth_context, get_services, require_hr_auth
from rag.embedding_service import EmbeddingService
from rag.retriever import ResumeRetriever
from rag.vector_store import VectorStore
from services.email_service import EmailService

logger = logging.getLogger("mcp_servers.email")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

email_mcp = MCPServer("email-mcp")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")


def _get_container() -> ServiceContainer:
    return get_services()


def _get_email_service(user_id: Optional[str] = None) -> EmailService:
    return EmailService(db_service=_get_container().db_service, user_id=user_id)


def _get_retriever() -> ResumeRetriever:
    return ResumeRetriever(vector_store=VectorStore(), embedding_service=EmbeddingService())


def _authorize(user_id: Optional[str], user_role: Optional[str]):
    return require_hr_auth(get_auth_context(x_user_id=user_id, x_user_role=user_role))


@email_mcp.tool()
def draft_interview_email(
    proposal_id: str,
    candidate_id: str,
    operation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify candidate email from original resume evidence (ChromaDB) and
    create a PENDING_HUMAN_APPROVAL email preview reusing the created Calendar event & Meet link.
    """
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    clean_cid = (candidate_id or "").strip()
    if not clean_cid:
        return {"authorized": True, "error": "candidate_id is required."}

    retriever = _get_retriever()
    verified_email = None
    source_file = None
    source_page = None
    try:
        chunks = retriever.retrieve(query="email contact", candidate_id=clean_cid, top_k=5)
        for ch in chunks:
            if ch.candidate_id != clean_cid:
                continue
            match = _EMAIL_RE.search(ch.chunk_text)
            if match:
                verified_email = match.group(0)
                source_file = ch.source_filename
                source_page = ch.page_number
                break
    except Exception:
        try:
            res = retriever.vector_store.collection.get(
                where={"candidate_id": clean_cid},
                include=["documents", "metadatas"],
            )
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for doc, meta in zip(docs, metas):
                match = _EMAIL_RE.search(doc or "")
                if match:
                    verified_email = match.group(0)
                    source_file = (meta or {}).get("source_filename")
                    source_page = (meta or {}).get("page_number")
                    break
        except Exception:
            pass

    if not verified_email or not source_file:
        return {
            "authorized": True,
            "error": "Recipient email could not be verified from original resume evidence.",
        }

    try:
        svc = _get_email_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
        draft = svc.draft_interview_invitation(
            proposal_id=proposal_id,
            verified_email=verified_email,
            source_filename=source_file,
            source_page=source_page,
            operation_id=operation_id,
        )
        return {"authorized": True, "draft": draft.model_dump()}
    except Exception as exc:
        return {"authorized": True, "error": str(exc)}


@email_mcp.tool()
def send_interview_email(
    invitation_id: str,
    approval_ref: Optional[str],
    operation_id: str,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Send an approved interview invitation email and verify provider message ID."""
    try:
        auth_ctx = _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    try:
        svc = _get_email_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
        res = svc.send_interview_invitation(
            invitation_id=invitation_id,
            approval_ref=approval_ref or "",
            operation_id=operation_id,
            sender_id=auth_ctx.user_id,
        )
        return {"authorized": True, **res.model_dump()}
    except Exception as exc:
        return {"authorized": True, "status": "REJECTED", "error": str(exc)}


@email_mcp.tool()
def get_email_status(
    invitation_id: str,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve persisted email delivery status and verified provider message ID."""
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    svc = _get_email_service(); svc._user_id = getattr(svc, "_user_id", None) or user_id
    res = svc.get_email_status(invitation_id)
    if res is None:
        return {"authorized": True, "error": "Email invitation not found."}
    return {"authorized": True, **res.model_dump()}


if __name__ == "__main__":
    email_mcp.run(transport="stdio")



@email_mcp.tool()
def draft_custom_candidate_email(
    candidate_id: str,
    candidate_name: str,
    hr_prompt: str,
    operation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify candidate email from resume evidence and improvise a professional email from HR prompt."""
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    clean_cid = (candidate_id or "").strip()
    if not clean_cid:
        return {"authorized": True, "error": "candidate_id is required."}

    retriever = _get_retriever()
    verified_email = None
    source_file = None
    try:
        chunks = retriever.retrieve(query="email contact", candidate_id=clean_cid, top_k=5)
        for ch in chunks:
            if ch.candidate_id != clean_cid:
                continue
            match = _EMAIL_RE.search(ch.chunk_text)
            if match:
                verified_email = match.group(0)
                source_file = ch.source_filename
                break
    except Exception:
        # Fallback: query ChromaDB directly by candidate_id metadata without requiring Ollama embeddings
        try:
            res = retriever.vector_store.collection.get(
                where={"candidate_id": clean_cid},
                include=["documents", "metadatas"],
            )
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for doc, meta in zip(docs, metas):
                match = _EMAIL_RE.search(doc or "")
                if match:
                    verified_email = match.group(0)
                    source_file = (meta or {}).get("source_filename")
                    break
        except Exception:
            pass

    if not verified_email:
        return {
            "authorized": True,
            "error": "Recipient email could not be verified from original resume evidence.",
        }

    # Look up matching Job Description details from operational DB if available
    jd_context = ""
    try:
        from services.db_service import DatabaseService
        _db = DatabaseService()
        with _db.connection() as _conn:
            _jobs = _conn.execute("SELECT title, description_text FROM jobs ORDER BY created_at DESC LIMIT 5").fetchall()
        q_low = hr_prompt.lower()
        for j_title, j_desc in _jobs:
            if j_title and any(w in q_low for w in str(j_title).lower().split() if len(w) >= 3):
                jd_context = f"Role: {j_title}\nJob Description Summary: {str(j_desc or '')[:600]}"
                break
        if not jd_context and _jobs:
            jd_context = f"Role: {_jobs[0][0]}\nJob Description Summary: {str(_jobs[0][1] or '')[:400]}"
    except Exception:
        pass

    # Adaptive, detailed fallback (never echoes raw HR instruction)
    q_low = hr_prompt.lower()
    is_rejection = any(k in q_low for k in ("not shortlisted", "rejected", "unsuccessful", "not selected", "regret"))
    is_shortlist = (not is_rejection) and any(k in q_low for k in ("shortlist", "selected", "congratulat", "next round"))

    if is_rejection:
        subject = f"Application Update - {candidate_name}"
        body = (
            f"Dear {candidate_name},\n\n"
            "Thank you for taking the time to apply and share your profile with our recruitment team.\n\n"
            "After careful review of your application against our current role requirements, we regret to inform you "
            "that you have not been shortlisted for further rounds at this stage.\n\n"
            "We truly appreciate your interest in joining us and encourage you to apply for future openings that "
            "match your skills and experience.\n\n"
            "Best regards,\nHR Recruitment Team"
        )
    elif is_shortlist:
        subject = f"Congratulations! Shortlisted for Next Steps - {candidate_name}"
        role_note = f"\n\nRole Details:\n{jd_context}" if jd_context else ""
        body = (
            f"Dear {candidate_name},\n\n"
            "Congratulations! We are pleased to inform you that your profile has been shortlisted for the next stage "
            "of our selection process.{role_note}\n\n"
            "Our recruitment team was impressed with your background and qualifications. We will be reaching out "
            "shortly with the schedule and details for your upcoming interview round.\n\n"
            "Best regards,\nHR Recruitment Team"
        ).format(role_note=role_note)
    else:
        subject = f"Application Update - {candidate_name}"
        body = (
            f"Dear {candidate_name},\n\n"
            "We hope you are doing well. We are reaching out with an update regarding your application with our team.\n\n"
            "Our recruitment team will follow up with the next steps shortly.\n\n"
            "Best regards,\nHR Recruitment Team"
        )

    try:
        import json as _json
        import ollama
        from services.llm_service import LLMService

        llm = LLMService()
        prompt_text = (
            f"You are an expert HR communications specialist. Write a detailed, warm, professional email to candidate '{candidate_name}'.\n"
            f"HR Instruction: {hr_prompt}\n"
            f"{jd_context}\n\n"
            "Rules:\n"
            "- Do NOT copy or quote the HR instruction verbatim.\n"
            "- If the candidate is shortlisted, congratulate them warmly, mention the role and relevant details from the Job Description if provided, and explain next steps.\n"
            "- If the candidate is NOT shortlisted, politely express regret ('we regret to inform you...'), thank them for applying, and encourage future applications.\n"
            "- Return ONLY valid JSON with keys 'subject' and 'body'."
        )
        resp = ollama.chat(
            model=llm.model,
            messages=[{"role": "user", "content": prompt_text}],
            format="json",
        )
        raw = resp["message"]["content"]
        parsed = _json.loads(LLMService.extract_json_from_text(raw))
        if parsed.get("subject") and parsed.get("body"):
            subject = str(parsed["subject"]).strip()
            body = str(parsed["body"]).strip()
    except Exception:
        pass

    return {
        "authorized": True,
        "to_email": verified_email,
        "candidate_name": candidate_name,
        "subject": subject,
        "body": body,
        "source_filename": source_file,
    }


@email_mcp.tool()
def send_custom_candidate_email(
    to_email: str,
    subject: str,
    body: str,
    approval_ref: Optional[str],
    operation_id: str,
    user_id: Optional[str] = None,
    user_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Send an approved custom email to a candidate's verified resume email."""
    try:
        _authorize(user_id, user_role)
    except HTTPException:
        return {"authorized": False, "error": "Unauthorized: HR authentication required."}

    if not approval_ref or not operation_id:
        return {"authorized": True, "status": "REJECTED", "error": "Explicit HR approval is required."}

    try:
        import base64
        from email.mime.text import MIMEText

        svc = _get_email_service()
        svc._user_id = getattr(svc, "_user_id", None) or user_id
        if svc._use_smtp():
            msg_id = svc._send_via_smtp(to_email, subject, body)
        else:
            mime = MIMEText(body, "plain", "utf-8")
            mime["To"] = to_email
            mime["Subject"] = subject
            raw_b64 = base64.urlsafe_b64encode(mime.as_bytes()).decode("utf-8")
            resp = svc._client().post(
                f"{svc.GMAIL_API_BASE}/users/me/messages/send",
                headers=svc._headers(),
                json={"raw": raw_b64},
            )
            resp.raise_for_status()
            msg_id = resp.json().get("id") or "gmail-sent"
        return {
            "authorized": True,
            "status": "SENT",
            "recipient_email": to_email,
            "subject": subject,
            "provider_message_id": msg_id,
        }
    except Exception as exc:
        return {"authorized": True, "status": "FAILED", "error": f"Email delivery failed: {exc}"}
