"""
Phase 3: EntityResolutionAgent Unit Tests (21 tests).
Uses temporary SQLite databases (never modifies production recruitment.db).
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from agents.recruiter_assistant.entity_resolution_agent import EntityResolutionAgent
from agents.recruiter_assistant.query_understanding_agent import QueryUnderstandingAgent
from schemas.assistant_schema import QueryPlan
from services.db_service import DatabaseService
from services.ops import AuthContext, CandidateSearchService


class TestPhase3EntityResolution(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_rec.db"
        self.db = DatabaseService(db_path=self.db_path)
        self._seed_candidates()
        self.mock_retriever = MagicMock()
        self.search_svc = CandidateSearchService(self.db, self.mock_retriever)
        self.hr_auth = AuthContext(
            user_id="hr-1",
            role="HR_RECRUITER",
            is_authenticated=True,
            email="hr@company.com",
            email_verified=True,
        )
        self.agent = EntityResolutionAgent(
            self.search_svc,
            auth_context=self.hr_auth,
            aliases={"Arjun Rao": ["AJ"], "Meera Sharma": ["MS"]},
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _seed_candidates(self):
        rows = [
            ("cand-arjun", "Arjun Rao", "arjun@example.com", "+91-9000000001", "arjun.pdf"),
            ("cand-meera", "Meera Sharma", "meera@example.com", "+91-9000000002", "meera.pdf"),
            ("cand-charlie", "Charlie Brown", "charlie@example.com", "+91-9000000003", "charlie.pdf"),
            ("cand-priya", "Priya Nair", "priya@example.com", "+91-9000000004", "priya.pdf"),
            ("cand-rahul1", "Rahul Verma", "rahul1@example.com", "+91-9000000005", "rahul1.pdf"),
            ("cand-rahul2", "Rahul Khanna", "rahul2@example.com", "+91-9000000006", "rahul2.pdf"),
            ("cand-dup1", "Ananya Das", "ananya1@example.com", "+91-9000000007", "ananya1.pdf"),
            ("cand-dup2", "Ananya Das", "ananya2@example.com", "+91-9000000008", "ananya2.pdf"),
        ]
        with self.db.connection() as conn:
            for cid, name, email, phone, fname in rows:
                conn.execute(
                    """
                    INSERT INTO candidates (candidate_id, full_name, email, phone, source_filename, content_hash, profile_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cid, name, email, phone, fname, f"hash-{cid}", "{}", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
                )

    def test_01_exact_full_name(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun Rao"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun"])
        self.assertEqual(res.resolved[0].resolution_method, "exact_name")

    def test_02_first_name_resolution(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Meera"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-meera"])
        self.assertEqual(res.resolved[0].resolution_method, "unique_first_name")

    def test_03_case_insensitive_matching(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["arjun rao", "MEERA"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun", "cand-meera"])

    def test_04_alias_resolution(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["AJ"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun"])
        self.assertEqual(res.resolved[0].resolution_method, "alias")

    def test_05_multiple_aliases(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["AJ", "MS"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun", "cand-meera"])

    def test_06_existing_candidate_id_validation(self):
        res = self.agent.resolve(QueryPlan(candidate_ids=["cand-charlie"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-charlie"])
        self.assertEqual(res.resolved[0].resolution_method, "exact_id")

    def test_07_invalid_candidate_id(self):
        res = self.agent.resolve(QueryPlan(candidate_ids=["cand-does-not-exist"]))
        self.assertEqual(res.resolved_candidate_ids, [])
        self.assertEqual(len(res.unresolved), 1)

    def test_08_two_candidates_mandatory_arjun_and_meera(self):
        qa = QueryUnderstandingAgent()
        plan = qa.understand("Give Arjun and Meera's phone numbers.")
        self.assertEqual(plan.candidate_names, ["Arjun", "Meera"])
        self.assertEqual(plan.expected_result_count, 2)
        res = self.agent.resolve(plan)
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun", "cand-meera"])
        self.assertEqual(res.resolved[0].original_query, "Arjun")
        self.assertEqual(res.resolved[1].original_query, "Meera")

    def test_09_four_candidates_resolution(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun", "Meera", "Charlie", "Priya"]))
        self.assertEqual(
            res.resolved_candidate_ids,
            ["cand-arjun", "cand-meera", "cand-charlie", "cand-priya"],
        )

    def test_10_duplicate_first_names_ambiguous(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Rahul"]))
        self.assertEqual(res.resolved_candidate_ids, [])
        self.assertEqual(len(res.ambiguous), 1)
        self.assertTrue(res.clarification_required)
        self.assertEqual(len(res.ambiguous[0].possible_matches), 2)

    def test_11_duplicate_full_names_ambiguous(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Ananya Das"]))
        self.assertEqual(res.resolved_candidate_ids, [])
        self.assertEqual(len(res.ambiguous), 1)
        self.assertTrue(res.clarification_required)

    def test_12_unknown_candidate(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Zackary"]))
        self.assertEqual(res.resolved_candidate_ids, [])
        self.assertEqual(len(res.unresolved), 1)
        self.assertEqual(res.unresolved[0].original_query, "Zackary")

    def test_13_misspelled_name_fuzzy(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun Roa"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun"])
        self.assertEqual(res.resolved[0].resolution_method, "fuzzy")

    def test_14_mixed_resolved_and_unresolved(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun", "UnknownPerson", "Meera"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun", "cand-meera"])
        self.assertEqual(len(res.unresolved), 1)
        self.assertEqual(res.unresolved[0].original_query, "UnknownPerson")

    def test_15_partial_resolution_with_ambiguous_and_resolved(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun", "Rahul"]))
        self.assertEqual(res.resolved_candidate_ids, ["cand-arjun"])
        self.assertEqual(len(res.ambiguous), 1)
        self.assertTrue(res.clarification_required)

    def test_16_empty_input(self):
        res = self.agent.resolve(QueryPlan(candidate_names=[]))
        self.assertEqual(res.resolved_candidate_ids, [])
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.ambiguous, [])

    def test_17_no_candidate_names_blank_string(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["   "]))
        self.assertEqual(len(res.unresolved), 1)

    def test_18_no_pii_exposed_in_possible_matches(self):
        res = self.agent.resolve(QueryPlan(candidate_names=["Rahul"]))
        for match in res.ambiguous[0].possible_matches:
            self.assertNotIn("phone", match)
            self.assertNotIn("email", match)

    def test_19_unauthorized_user_denied(self):
        unauth = AuthContext(user_id="u-0", role="UNAUTHORIZED", is_authenticated=True)
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun"]), auth_context=unauth)
        self.assertTrue(res.unauthorized)
        self.assertEqual(res.resolved_candidate_ids, [])

    def test_20_unauthenticated_user_denied(self):
        unauth = AuthContext(user_id="u-0", role="HR_RECRUITER", is_authenticated=False)
        res = self.agent.resolve(QueryPlan(candidate_names=["Arjun"]), auth_context=unauth)
        self.assertTrue(res.unauthorized)
        self.assertEqual(res.resolved_candidate_ids, [])

    def test_21_plan_aliases_override_supported(self):
        plan = QueryPlan(candidate_names=["M-Boss"], aliases={"Meera Sharma": ["M-Boss"]})
        res = self.agent.resolve(plan)
        self.assertEqual(res.resolved_candidate_ids, ["cand-meera"])


if __name__ == "__main__":
    unittest.main()
