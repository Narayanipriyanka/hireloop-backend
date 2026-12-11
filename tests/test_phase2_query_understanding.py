"""
Phase 2: Robust Query Understanding Unit Tests (22 tests).
Tests multi-candidate extraction, imperative verb stripping, possessives,
projects, comparisons, skill searches, pronouns, and ambiguous queries.
"""
import unittest

from agents.recruiter_assistant.query_understanding_agent import QueryUnderstandingAgent
from schemas.assistant_schema import AssistantIntent, ConversationContext


class TestPhase2QueryUnderstanding(unittest.TestCase):
    def setUp(self):
        self.qa = QueryUnderstandingAgent(llm_service=None)

    def test_01_mandatory_regression_arjun_and_meera_phones(self):
        plan = self.qa.understand("Give Arjun and Meera's phone numbers.")
        self.assertEqual(plan.intent, AssistantIntent.CANDIDATE_PROFILE)
        self.assertEqual(plan.candidate_names, ["Arjun", "Meera"])
        self.assertEqual(plan.requested_fields, ["phone"])
        self.assertEqual(plan.expected_result_count, 2)

    def test_02_three_candidates_phone_numbers(self):
        plan = self.qa.understand("Give Arjun, Meera and Charlie's phone numbers.")
        self.assertEqual(plan.candidate_names, ["Arjun", "Meera", "Charlie"])
        self.assertEqual(plan.requested_fields, ["phone"])
        self.assertEqual(plan.expected_result_count, 3)

    def test_03_four_candidates_addresses(self):
        plan = self.qa.understand("Show Arjun, Meera, Charlie and Priya's residential addresses.")
        self.assertEqual(plan.candidate_names, ["Arjun", "Meera", "Charlie", "Priya"])
        self.assertIn("address", plan.requested_fields)
        self.assertEqual(plan.expected_result_count, 4)

    def test_04_full_names_preserved(self):
        plan = self.qa.understand("Fetch Arjun Rao and Meera Sharma's email addresses.")
        self.assertEqual(plan.candidate_names, ["Arjun Rao", "Meera Sharma"])
        self.assertIn("email", plan.requested_fields)
        self.assertEqual(plan.expected_result_count, 2)

    def test_05_imperative_verb_give(self):
        plan = self.qa.understand("Give me Arjun's phone number.")
        self.assertEqual(plan.candidate_names, ["Arjun"])

    def test_06_imperative_verb_show(self):
        plan = self.qa.understand("Show Meera's email.")
        self.assertEqual(plan.candidate_names, ["Meera"])

    def test_07_imperative_verb_find(self):
        plan = self.qa.understand("Find Arjun Rao's projects.")
        self.assertEqual(plan.candidate_names, ["Arjun Rao"])
        self.assertIn("projects", plan.requested_fields)

    def test_08_imperative_verb_get(self):
        plan = self.qa.understand("Get Meera's phone and email.")
        self.assertEqual(plan.candidate_names, ["Meera"])
        self.assertEqual(plan.requested_fields, ["phone", "email"])

    def test_09_imperative_verb_tell(self):
        plan = self.qa.understand("Tell me about Arjun Rao.")
        self.assertEqual(plan.candidate_names, ["Arjun Rao"])
        self.assertEqual(plan.requested_fields, ["all"])

    def test_10_imperative_verb_retrieve_and_display(self):
        p1 = self.qa.understand("Retrieve Charlie's phone.")
        p2 = self.qa.understand("Display Priya's email.")
        self.assertEqual(p1.candidate_names, ["Charlie"])
        self.assertEqual(p2.candidate_names, ["Priya"])

    def test_11_imperative_verb_provide_and_check(self):
        p1 = self.qa.understand("Provide Arjun's mobile number.")
        p2 = self.qa.understand("Check Meera's address.")
        self.assertEqual(p1.candidate_names, ["Arjun"])
        self.assertEqual(p2.candidate_names, ["Meera"])

    def test_12_compare_projects(self):
        plan = self.qa.understand("Compare Arjun and Meera's Spring Boot projects.")
        self.assertEqual(plan.intent, AssistantIntent.COMPARE_CANDIDATES)
        self.assertEqual(plan.candidate_names, ["Arjun", "Meera"])
        self.assertIn("Spring Boot", plan.requested_projects)
        self.assertIn("projects", plan.comparison_criteria)

    def test_13_skill_search_java_postgres_aws(self):
        plan = self.qa.understand("Find candidates who worked on Java, PostgreSQL and AWS.")
        self.assertEqual(plan.intent, AssistantIntent.SEARCH_CANDIDATES)
        self.assertEqual(set(plan.skills), {"java", "postgresql", "aws"})
        self.assertEqual(plan.candidate_names, [])

    def test_14_multiple_fields_multiple_candidates(self):
        plan = self.qa.understand("List Arjun and Meera's phone, email, and skills.")
        self.assertEqual(plan.candidate_names, ["Arjun", "Meera"])
        self.assertEqual(plan.requested_fields, ["phone", "email", "skills"])
        self.assertEqual(len(plan.retrieval_tasks), 2)

    def test_15_multiple_projects_extracted(self):
        plan = self.qa.understand("Show Arjun's Docker, Kubernetes, and FastAPI projects.")
        self.assertEqual(plan.candidate_names, ["Arjun"])
        self.assertIn("Docker", plan.requested_projects)
        self.assertIn("Kubernetes", plan.requested_projects)
        self.assertIn("FastAPI", plan.requested_projects)

    def test_16_unexpected_sentence_structure(self):
        plan = self.qa.understand("Phone numbers for both Arjun Rao and Meera Sharma, please.")
        self.assertEqual(plan.candidate_names, ["Arjun Rao", "Meera Sharma"])
        self.assertIn("phone", plan.requested_fields)

    def test_17_typographical_variation_numer(self):
        plan = self.qa.understand("Give Arjun's phone numer.")
        self.assertEqual(plan.candidate_names, ["Arjun"])
        self.assertIn("phone", plan.requested_fields)

    def test_18_ambiguous_empty_query(self):
        plan = self.qa.understand("   ")
        self.assertEqual(plan.intent, AssistantIntent.CLARIFICATION_NEEDED)
        self.assertTrue(plan.is_ambiguous)

    def test_19_ambiguous_pronoun_without_context(self):
        plan = self.qa.understand("What is his phone number?")
        self.assertEqual(plan.intent, AssistantIntent.CLARIFICATION_NEEDED)
        self.assertTrue(plan.is_ambiguous)

    def test_20_ambiguous_pronoun_with_multiple_candidates_in_context(self):
        ctx = ConversationContext(last_candidate_ids=["c1", "c2"])
        plan = self.qa.understand("Show her email.", context=ctx)
        self.assertEqual(plan.intent, AssistantIntent.CLARIFICATION_NEEDED)
        self.assertTrue(plan.is_ambiguous)

    def test_21_follow_up_compare_first_two(self):
        ctx = ConversationContext(last_candidate_ids=["c1", "c2"], last_job_id="j1")
        plan = self.qa.understand("Compare the first two", context=ctx)
        self.assertEqual(plan.intent, AssistantIntent.COMPARE_CANDIDATES)
        self.assertEqual(plan.candidate_ids, ["c1", "c2"])

    def test_22_entity_types_and_backward_compatibility(self):
        plan = self.qa.understand("Give Arjun and Meera's phone numbers.")
        self.assertEqual(plan.entity_types, {"Arjun": "candidate", "Meera": "candidate"})
        self.assertEqual(plan.requested_attributes, ["phone"])


if __name__ == "__main__":
    unittest.main()

