"""
Phase 9: Portal Authentication & UI Upgrade Tests.
Verifies Google Sign-In URL, Cognito Logout URL, endpoint separation, and portal UI module imports.
"""
import unittest
from urllib.parse import urlparse, parse_qs

from services.auth_service import AuthService


class TestPortalAuthUI(unittest.TestCase):
    def setUp(self):
        self.auth = AuthService(
            region="ap-south-1",
            user_pool_id="ap-south-1_TestPool",
            client_id="client-123",
            domain="https://test.auth.ap-south-1.amazoncognito.com",
            redirect_uri="http://localhost:8501/",
        )

    def test_google_authorize_url_and_logout_url(self):
        _, challenge = self.auth.generate_pkce_pair()
        auth_url = self.auth.build_authorize_url(
            state="st-1", nonce="nn-1", code_challenge=challenge, identity_provider="Google"
        )
        self.assertIn("identity_provider=Google", auth_url)
        self.assertIn("code_challenge_method=S256", auth_url)

        logout_url = self.auth.build_logout_url()
        self.assertIn("/logout?", logout_url)
        self.assertIn("client_id=client-123", logout_url)
        self.assertIn("logout_uri=http%3A%2F%2Flocalhost%3A8501%2F", logout_url)

    # ---- NEW: Endpoint separation tests ----

    def test_authorize_url_uses_oauth2_authorize_endpoint(self):
        """Login URL MUST use /oauth2/authorize, never /login or /logout."""
        _, challenge = self.auth.generate_pkce_pair()
        auth_url = self.auth.build_authorize_url(
            state="s1", nonce="n1", code_challenge=challenge, identity_provider="Google"
        )
        parsed = urlparse(auth_url)
        self.assertEqual(parsed.path, "/oauth2/authorize")
        # Must NOT contain logout parameters
        qs = parse_qs(parsed.query)
        self.assertNotIn("logout_uri", qs)

    def test_authorize_url_contains_all_required_params(self):
        """Authorization URL must include all OIDC + PKCE + Google IdP params."""
        _, challenge = self.auth.generate_pkce_pair()
        auth_url = self.auth.build_authorize_url(
            state="st-abc", nonce="nn-xyz", code_challenge=challenge, identity_provider="Google"
        )
        parsed = urlparse(auth_url)
        qs = parse_qs(parsed.query)
        self.assertEqual(qs["client_id"], ["client-123"])
        self.assertEqual(qs["response_type"], ["code"])
        self.assertEqual(qs["scope"], ["openid email profile"])
        self.assertEqual(qs["redirect_uri"], ["http://localhost:8501/"])
        self.assertEqual(qs["identity_provider"], ["Google"])
        self.assertEqual(qs["state"], ["st-abc"])
        self.assertEqual(qs["nonce"], ["nn-xyz"])
        self.assertEqual(qs["code_challenge"], [challenge])
        self.assertEqual(qs["code_challenge_method"], ["S256"])

    def test_logout_url_uses_logout_endpoint(self):
        """Logout URL MUST use /logout, never /oauth2/authorize or /login."""
        logout_url = self.auth.build_logout_url()
        parsed = urlparse(logout_url)
        self.assertEqual(parsed.path, "/logout")
        # Must NOT contain authorize parameters
        qs = parse_qs(parsed.query)
        self.assertNotIn("response_type", qs)
        self.assertNotIn("code_challenge", qs)
        self.assertNotIn("code_challenge_method", qs)
        self.assertNotIn("identity_provider", qs)
        self.assertNotIn("state", qs)
        self.assertNotIn("nonce", qs)
        self.assertNotIn("scope", qs)
        self.assertNotIn("redirect_uri", qs)

    def test_logout_url_contains_required_params(self):
        """Logout URL must include client_id and logout_uri."""
        logout_url = self.auth.build_logout_url()
        parsed = urlparse(logout_url)
        qs = parse_qs(parsed.query)
        self.assertEqual(qs["client_id"], ["client-123"])
        self.assertEqual(qs["logout_uri"], ["http://localhost:8501/"])

    def test_logout_url_custom_logout_uri(self):
        """Logout URL accepts a custom logout_uri override."""
        logout_url = self.auth.build_logout_url(logout_uri="https://example.com/signed-out")
        parsed = urlparse(logout_url)
        qs = parse_qs(parsed.query)
        self.assertEqual(qs["logout_uri"], ["https://example.com/signed-out"])

    def test_authorize_and_logout_use_same_domain(self):
        """Both URLs must share the same Cognito domain and client_id."""
        _, challenge = self.auth.generate_pkce_pair()
        auth_url = self.auth.build_authorize_url(
            state="s1", nonce="n1", code_challenge=challenge
        )
        logout_url = self.auth.build_logout_url()
        self.assertEqual(urlparse(auth_url).netloc, urlparse(logout_url).netloc)
        self.assertEqual(
            urlparse(auth_url).netloc,
            "test.auth.ap-south-1.amazoncognito.com",
        )
        self.assertEqual(
            parse_qs(urlparse(auth_url).query)["client_id"],
            parse_qs(urlparse(logout_url).query)["client_id"],
        )

    def test_authorize_url_without_identity_provider(self):
        """Omitting identity_provider still produces a valid authorize URL."""
        _, challenge = self.auth.generate_pkce_pair()
        auth_url = self.auth.build_authorize_url(
            state="s1", nonce="n1", code_challenge=challenge, identity_provider=None
        )
        parsed = urlparse(auth_url)
        self.assertEqual(parsed.path, "/oauth2/authorize")
        qs = parse_qs(parsed.query)
        self.assertNotIn("identity_provider", qs)
        # All other required params still present
        self.assertIn("response_type", qs)
        self.assertIn("code_challenge_method", qs)

    def test_portal_ui_modules_import_cleanly(self):
        from ui.auth_landing import render_auth_landing
        from ui.portal_dashboard import (
            render_email_invitations_view,
            render_interview_scheduling_view,
            render_portal_dashboard,
            render_settings_view,
        )
        from ui.styles import CUSTOM_CSS

        self.assertTrue(callable(render_auth_landing))
        self.assertTrue(callable(render_portal_dashboard))
        self.assertTrue(callable(render_interview_scheduling_view))
        self.assertTrue(callable(render_email_invitations_view))
        self.assertTrue(callable(render_settings_view))
        self.assertIn("#0F172A", CUSTOM_CSS)


if __name__ == "__main__":
    unittest.main()

