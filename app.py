"""
Streamlit Web Application Entry Point:
AI Recruitment Operations Portal (Authenticated SaaS Shell).
"""
from datetime import datetime, timezone
import streamlit as st

st.set_page_config(
    page_title="AI Recruitment Operations",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

import utils.compat  # noqa: F401
from services.auth_service import AuthService, has_permission
from services.screening_service import ScreeningService
from ui.auth_landing import render_auth_landing
from ui.candidate_details import render_candidate_details
from ui.comparison import render_comparison
from ui.dashboard import render_overview
from ui.portal_dashboard import (
    render_email_invitations_view,
    render_interview_scheduling_view,
    render_portal_dashboard,
    render_settings_view,
)
from ui.recruiter_assistant import render_recruiter_assistant
from ui.recruitment_ops import render_recruitment_operations
from ui.report_download import render_report_downloads
from ui.results_section import render_results_section
from ui.styles import CUSTOM_CSS
from ui.upload_section import render_upload_section

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "screening_result" not in st.session_state:
    st.session_state["screening_result"] = None
if "is_screening" not in st.session_state:
    st.session_state["is_screening"] = False
if "service" not in st.session_state:
    st.session_state["service"] = ScreeningService()

auth_svc = AuthService()
active_auth = st.session_state.get("auth_context")
if active_auth and active_auth.expires_at is not None:
    if datetime.now(timezone.utc).timestamp() >= active_auth.expires_at:
        st.session_state.pop("auth_context", None)
        active_auth = None

# Google OAuth Callback Handler (runs before auth gate so new-tab / session-reset redirects succeed)
_qp = st.query_params
if "code" in _qp and "state" in _qp:
    from services.google_oauth_service import GoogleOAuthService
    _google_oauth = GoogleOAuthService()
    if _google_oauth.is_configured and _google_oauth.has_pending_state(_qp["state"]):
        try:
            _g_result = _google_oauth.complete_callback(
                code=_qp["code"],
                state=_qp["state"],
                expected_user_id=active_auth.user_id if active_auth else None,
            )
            st.query_params.clear()
            if not active_auth or not active_auth.is_authenticated:
                from services.ops.candidate_retrieval_service import AuthContext
                active_auth = AuthContext(
                    user_id=_g_result["user_id"],
                    is_authenticated=True,
                    role="HR_ADMIN",
                )
                st.session_state["auth_context"] = active_auth
            st.session_state["google_oauth_success"] = (
                "Connection established! Google Calendar & Gmail connected successfully."
            )
            st.rerun()
        except Exception as _g_exc:
            st.query_params.clear()
            st.error(f"Google OAuth connection failed: {_g_exc}")

# Unauthenticated Gate: show ONLY the dedicated Google Sign-In landing page
if not active_auth or not active_auth.is_authenticated:
    render_auth_landing(auth_svc)
    st.stop()

# Role Gate: deny UNAUTHORIZED accounts
if active_auth.role == "UNAUTHORIZED":
    st.error("Access Denied: Your Google account is not assigned to an approved HR group.")
    if auth_svc.is_configured:
        st.link_button("Logout from Cognito", auth_svc.build_logout_url(), use_container_width=False)
    if st.button("Clear Session"):
        st.session_state.clear()
        st.rerun()
    st.stop()

if st.session_state.get("google_oauth_success"):
    st.success(st.session_state.pop("google_oauth_success"))

NAV_ITEMS = [
    "🏠 Dashboard",
    "📄 Resume Screening",
    "👤 Candidates",
    "⚖️ Candidate Comparison",
    "💬 Recruiter AI Assistant",
    "📅 Interview Scheduling",
    "✉️ Email Invitations",
    "📜 Screening History",
    "📊 Analytics",
    "⚙️ Settings",
]

if "nav_choice" not in st.session_state or st.session_state["nav_choice"] not in NAV_ITEMS:
    st.session_state["nav_choice"] = NAV_ITEMS[0]

nav_choice = st.session_state["nav_choice"]

with st.sidebar:
    st.markdown("## 🎯 AI Recruitment Ops")
    st.caption("Navigation")
    for _item in NAV_ITEMS:
        _is_active = _item == nav_choice
        if st.button(
            _item,
            key=f"nav_btn_{_item}",
            type="primary" if _is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_choice"] = _item
            st.rerun()
    st.divider()
    st.caption(f"Signed in: {active_auth.email or active_auth.user_id}")
    st.caption(f"Role: {active_auth.role}")
    if auth_svc.is_configured:
        st.link_button("Logout (Cognito)", auth_svc.build_logout_url(), use_container_width=True)

if nav_choice != "💬 Recruiter AI Assistant":
    st.markdown('<div class="chatbot-fab-anchor"></div>', unsafe_allow_html=True)
    if st.button("💬", key="chatbot_fab_btn", help="Open Recruiter AI Assistant"):
        st.session_state["nav_choice"] = "💬 Recruiter AI Assistant"
        st.rerun()
    if st.button("Clear Local Session", use_container_width=True):
        for k in ["auth_context", "assistant_messages", "assistant_context", "screening_result", "ops_workflow"]:
            st.session_state.pop(k, None)
        st.rerun()

# Consistent Portal Header
st.markdown(
    f"""
    <div class="portal-header">
        <div><strong>AI Recruitment Operations</strong> &nbsp;|&nbsp; {nav_choice}</div>
        <div>
            <span style="color:#475569; font-size:13px; margin-right:10px;">{active_auth.email or active_auth.user_id}</span>
            <span class="role-badge">{active_auth.role}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

svc = st.session_state["service"]

if nav_choice == "🏠 Dashboard":
    render_portal_dashboard(svc.db_service)
elif nav_choice == "💬 Recruiter AI Assistant":
    render_recruiter_assistant(svc.db_service, svc.retriever, svc.llm_service)
elif nav_choice in {"👤 Candidates", "⚖️ Candidate Comparison", "📊 Analytics"}:
    render_recruitment_operations(svc.db_service, svc.retriever)
elif nav_choice == "📅 Interview Scheduling":
    render_interview_scheduling_view(svc.db_service)
elif nav_choice == "✉️ Email Invitations":
    render_email_invitations_view(svc.db_service)
elif nav_choice == "⚙️ Settings":
    render_settings_view(active_auth)
elif nav_choice == "📜 Screening History":
    past_runs = svc.db_service.list_screening_runs(limit=20)
    if not past_runs:
        st.info("No saved screening runs yet.")
    else:
        run_map = {f"{r['job_title']} ({r['created_at'][:16].replace('T', ' ')})": r["run_id"] for r in past_runs}
        sel = st.selectbox("Select a past screening run", options=list(run_map.keys()))
        if sel and st.button("Load Run", type="primary"):
            res = svc.db_service.load_screening_result(run_map[sel])
            if res:
                st.session_state["screening_result"] = res
                st.success(f"Loaded {len(res.reports)} report(s).")
        if st.session_state["screening_result"]:
            res = st.session_state["screening_result"]
            render_results_section(res.reports)
            render_comparison(res.reports)
            render_report_downloads(res.reports, duration_seconds=res.execution_duration_seconds)
else:
    # 📄 Resume Screening
    res = st.session_state.get("screening_result")
    reports = res.reports if res else []
    render_overview(
        reports=reports,
        total_processed=res.total_resumes_processed if res else 0,
        duplicates_skipped=res.duplicates_skipped if res else 0,
        errors=res.errors if res else {},
    )
    st.divider()
    jd_text, jd_bytes, jd_filename, resume_items = render_upload_section()
    if st.button("🚀 Start Screening", type="primary", disabled=st.session_state["is_screening"]):
        jd_input = jd_bytes if jd_bytes is not None else jd_text
        if not jd_input or (isinstance(jd_input, str) and not jd_input.strip()):
            st.error("Please provide a Job Description before screening.")
        elif not resume_items:
            st.error("Please upload at least one Candidate Resume.")
        else:
            st.session_state["is_screening"] = True
            with st.spinner("Running local multi-agent screening..."):
                try:
                    st.session_state["screening_result"] = svc.screen_resumes(
                        job_description_input=jd_input,
                        resume_inputs=resume_items,
                        jd_filename=jd_filename or "job_description.txt",
                    )
                finally:
                    st.session_state["is_screening"] = False
                    st.rerun()
    if reports:
        st.divider()
        sel_name = render_results_section(reports)
        if sel_name:
            sel_rep = next((r for r in reports if r.candidate_name == sel_name), None)
            if sel_rep:
                render_candidate_details(sel_rep)
        render_comparison(reports)
        render_report_downloads(reports, duration_seconds=res.execution_duration_seconds if res else 0.0)
