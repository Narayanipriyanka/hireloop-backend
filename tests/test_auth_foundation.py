"""
Phase 5.2: HR Authentication & Authorization Foundation Tests.
Uses ephemeral RSA keys with PyJWT (no live AWS Cognito calls).
"""
from datetime import datetime, timedelta, timezone
import unittest

from cryptography.hazmat.primitives.asymmetric import rsa
import jwt

from services.auth_service import AuthService, has_permission
from services.ops.candidate_retrieval_service import AuthContext


class TestAuthFoundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.public_key = cls.private_key.public_key()

    def setUp(self):
        self.auth_svc = AuthService(
            region="ap-south-1",
            user_pool_id="ap-south-1_TestPool",
            client_id="test-client-id",
            domain="https://test.auth.ap-south-1.amazoncognito.com",
            redirect_uri="http://localhost:8501/",
        )

    def _mint_token(self, **overrides) -> str:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": "user-sub-123",
            "email": "hr@company.com",
            "email_verified": True,
            "cognito:groups": ["HR_RECRUITER"],
            "iss": self.auth_svc.issuer,
            "aud": self.auth_svc.client_id,
            "nonce": "nonce-1",
            "exp": int((now + timedelta(minutes=15)).timestamp()),
        }
        payload.update(overrides)
        return jwt.encode(payload, self.private_key, algorithm="RS256")

    def test_valid_id_token_and_pkce_flow(self):
        verifier, challenge = self.auth_svc.generate_pkce_pair()
        self.assertTrue(len(verifier) > 20)
        self.assertTrue(len(challenge) > 20)
        url = self.auth_svc.build_authorize_url(state="s1", nonce="nonce-1", code_challenge=challenge)
        self.assertIn("code_challenge_method=S256", url)

        token = self._mint_token()
        ctx = self.auth_svc.verify_id_token(token, signing_key=self.public_key, expected_nonce="nonce-1")
        self.assertTrue(ctx.is_authenticated)
        self.assertEqual(ctx.user_id, "user-sub-123")
        self.assertEqual(ctx.role, "HR_RECRUITER")
        self.assertTrue(has_permission(ctx, "read_pii"))

    def test_invalid_expired_issuer_audience_and_unverified_email_rejected(self):
        # Expired
        expired = self._mint_token(exp=int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()))
        with self.assertRaises(jwt.ExpiredSignatureError):
            self.auth_svc.verify_id_token(expired, signing_key=self.public_key)

        # Wrong issuer
        bad_iss = self._mint_token(iss="https://evil.example.com")
        with self.assertRaises(jwt.InvalidIssuerError):
            self.auth_svc.verify_id_token(bad_iss, signing_key=self.public_key)

        # Wrong audience
        bad_aud = self._mint_token(aud="other-client")
        with self.assertRaises(jwt.InvalidAudienceError):
            self.auth_svc.verify_id_token(bad_aud, signing_key=self.public_key)

        # Unverified email
        unverified = self._mint_token(email_verified=False)
        with self.assertRaises(PermissionError):
            self.auth_svc.verify_id_token(unverified, signing_key=self.public_key)

    def test_role_permission_boundaries(self):
        viewer = AuthContext(user_id="v1", role="HR_VIEWER", is_authenticated=True)
        self.assertTrue(has_permission(viewer, "read_non_pii"))
        self.assertFalse(has_permission(viewer, "read_pii"))

        super_admin = AuthContext(user_id="sa1", role="SUPER_ADMIN", is_authenticated=True)
        self.assertTrue(has_permission(super_admin, "platform_admin"))
        self.assertFalse(has_permission(super_admin, "read_pii"))

        hr_admin = AuthContext(user_id="ha1", role="HR_ADMIN", is_authenticated=True)
        self.assertTrue(has_permission(hr_admin, "read_pii"))
        self.assertTrue(has_permission(hr_admin, "manage_hr"))

    def test_oauth_callback_state_and_token_exchange(self):
        from unittest.mock import MagicMock
        token = self._mint_token()
        mock_http = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"id_token": token}
        mock_resp.raise_for_status.return_value = None
        mock_http.post.return_value = mock_resp

        with self.assertRaises(ValueError):
            self.auth_svc.complete_oauth_callback(
                code="c1", state="wrong", expected_state="s1",
                code_verifier="v1", expected_nonce="nonce-1",
                signing_key=self.public_key, http_client=mock_http,
            )

        ctx = self.auth_svc.complete_oauth_callback(
            code="c1", state="s1", expected_state="s1",
            code_verifier="v1", expected_nonce="nonce-1",
            signing_key=self.public_key, http_client=mock_http,
        )
        self.assertTrue(ctx.is_authenticated)
        self.assertEqual(ctx.role, "HR_RECRUITER")

    def test_expired_session_denied_by_has_permission(self):
        expired_ctx = AuthContext(
            user_id="u1",
            role="HR_RECRUITER",
            is_authenticated=True,
            expires_at=(datetime.now(timezone.utc) - timedelta(seconds=10)).timestamp(),
        )
        self.assertFalse(has_permission(expired_ctx, "read_pii"))

    def test_missing_or_unapproved_group_denied_by_default(self):
        no_group_token = self._mint_token(**{"cognito:groups": []})
        ctx_no_group = self.auth_svc.verify_id_token(no_group_token, signing_key=self.public_key, expected_nonce="nonce-1")
        self.assertEqual(ctx_no_group.role, "UNAUTHORIZED")
        self.assertFalse(has_permission(ctx_no_group, "read_pii"))
        self.assertFalse(has_permission(ctx_no_group, "read_non_pii"))

        other_group_token = self._mint_token(**{"cognito:groups": ["MARKETING"]})
        ctx_other = self.auth_svc.verify_id_token(other_group_token, signing_key=self.public_key, expected_nonce="nonce-1")
        self.assertEqual(ctx_other.role, "UNAUTHORIZED")
        self.assertFalse(has_permission(ctx_other, "read_pii"))

    def test_server_side_oauth_flow_single_use(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "oauth_tx.db"
            self.auth_svc.register_oauth_flow("st-xyz", "ver-xyz", "non-xyz", db_path=db_path)
            self.assertEqual(self.auth_svc.consume_oauth_flow("st-xyz", db_path=db_path), ("ver-xyz", "non-xyz"))
            # Replay protection: second consume returns None
            self.assertIsNone(self.auth_svc.consume_oauth_flow("st-xyz", db_path=db_path))

    def test_oauth_flow_expired_and_missing_state(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "oauth_tx.db"
            # Missing state
            self.assertIsNone(self.auth_svc.consume_oauth_flow("", db_path=db_path))
            self.assertIsNone(self.auth_svc.consume_oauth_flow("unknown-state", db_path=db_path))

            # Expired state (negative TTL)
            self.auth_svc.register_oauth_flow("st-exp", "ver-exp", "non-exp", db_path=db_path, ttl_seconds=-1.0)
            self.assertIsNone(self.auth_svc.consume_oauth_flow("st-exp", db_path=db_path))

    def test_pkce_verifier_mismatch_and_token_exchange_failure(self):
        from unittest.mock import MagicMock
        import httpx

        mock_http = MagicMock()
        req = httpx.Request("POST", "https://test.auth.ap-south-1.amazoncognito.com/oauth2/token")
        resp = httpx.Response(400, request=req, json={"error": "invalid_grant"})
        mock_http.post.return_value = resp

        with self.assertRaises(httpx.HTTPStatusError):
            self.auth_svc.complete_oauth_callback(
                code="c1", state="s1", expected_state="s1",
                code_verifier="wrong-verifier", expected_nonce="nonce-1",
                signing_key=self.public_key, http_client=mock_http,
            )

    def test_first_time_google_federation_and_group_authorization(self):
        # Federated user WITHOUT an approved HR group -> UNAUTHORIZED (deny-by-default)
        fed_no_group = self._mint_token(
            email="new.google.user@gmail.com",
            email_verified=True,
            identities=[{"providerName": "Google", "userId": "10987654321"}],
            **{"cognito:groups": []},
        )
        ctx_denied = self.auth_svc.verify_id_token(
            fed_no_group, signing_key=self.public_key, expected_nonce="nonce-1"
        )
        self.assertTrue(ctx_denied.is_authenticated)
        self.assertEqual(ctx_denied.role, "UNAUTHORIZED")
        self.assertFalse(has_permission(ctx_denied, "read_non_pii"))
        self.assertFalse(has_permission(ctx_denied, "read_pii"))

        # Approved federated HR user -> allowed
        fed_hr = self._mint_token(
            email="recruiter@company.com",
            email_verified=True,
            identities=[{"providerName": "Google", "userId": "10987654322"}],
            **{"cognito:groups": ["HR_RECRUITER"]},
        )
        ctx_hr = self.auth_svc.verify_id_token(
            fed_hr, signing_key=self.public_key, expected_nonce="nonce-1"
        )
        self.assertTrue(ctx_hr.is_authenticated)
        self.assertEqual(ctx_hr.role, "HR_RECRUITER")
        self.assertTrue(has_permission(ctx_hr, "read_non_pii"))
        self.assertTrue(has_permission(ctx_hr, "read_pii"))


if __name__ == "__main__":
    unittest.main()

