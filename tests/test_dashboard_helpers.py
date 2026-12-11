"""
Unit tests for Step 6: Streamlit Dashboard Helper Functions.
Tests:
- Serialization to JSON, CSV, and Markdown.
- Metric calculation accuracy.
- Handling empty report lists and edge cases.
"""
import json
import unittest

from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    RequirementMatch,
    ResumeEvidence,
    ScoreBreakdown,
)
from ui.report_download import (
    reports_to_json,
    reports_to_csv,
    reports_to_markdown,
    reports_to_pdf,
)


class TestDashboardHelpers(unittest.TestCase):

    def setUp(self):
        match_item = RequirementMatch(
            requirement_name="Python Backend",
            is_mandatory=True,
            is_met=True,
            confidence_score=0.95,
            evidence=[
                ResumeEvidence(
                    quote="4 years developing APIs in Python",
                    source_file="alice.pdf",
                    page_number=1,
                    relevance_score=0.88,
                )
            ],
            comment="Verified from resume experience",
        )

        self.sample_report = CandidateEvaluationReport(
            candidate_id="cand_test_01",
            source_filename="alice.pdf",
            candidate_name="Alice Johnson",
            job_title="Senior Python Engineer",
            scores=ScoreBreakdown(
                mandatory_score=100.0,
                optional_score=50.0,
                overall_match_score=85.0,
            ),
            matched_requirements=[match_item],
            partially_matched_requirements=[],
            missing_requirements=["Docker"],
            unverified_requirements=[],
            strengths=["Strong Python foundation"],
            areas_for_review=["Assess Docker experience in interview"],
            summary="Strong candidate matching core requirements.",
        )

    def test_reports_to_json_serialization(self):
        """Verify report serialization into valid JSON string with matching keys."""
        json_str = reports_to_json([self.sample_report])
        data = json.loads(json_str)

        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["candidate_name"], "Alice Johnson")
        self.assertEqual(data[0]["scores"]["overall_match_score"], 85.0)
        self.assertEqual(data[0]["matched_requirements"][0]["requirement_name"], "Python Backend")
        self.assertEqual(data[0]["matched_requirements"][0]["evidence"][0]["page_number"], 1)

    def test_reports_to_csv_serialization(self):
        """Verify report serialization into valid CSV containing core columns."""
        csv_str = reports_to_csv([self.sample_report])
        lines = csv_str.strip().split("\n")

        self.assertGreaterEqual(len(lines), 2)  # Header + 1 row
        header = lines[0]
        self.assertIn("candidate_name", header)
        self.assertIn("overall_match_score", header)
        self.assertIn("mandatory_score", header)
        self.assertIn("Alice Johnson", lines[1])
        self.assertIn("85.0", lines[1])

    def test_reports_to_markdown_serialization(self):
        """Verify markdown report generation with citations and disclaimer."""
        md_str = reports_to_markdown([self.sample_report])

        self.assertIn("# AI Resume Screening & Candidate Evaluation Session Report", md_str)
        self.assertIn("Alice Johnson", md_str)
        self.assertIn("**Overall Match:** 85.0%", md_str)
        self.assertIn("Python Backend", md_str)
        self.assertIn("4 years developing APIs in Python", md_str)
        self.assertIn("Page 1", md_str)
        self.assertIn("Docker", md_str)
        self.assertIn("Human-in-the-Loop Notice", md_str)

    def test_reports_to_pdf_generation(self):
        """Verify PDF report generation produces valid readable PDF bytes."""
        import pypdf
        import io

        pdf_bytes = reports_to_pdf([self.sample_report], duration_seconds=12.34)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 100)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

        # Verify readability with pypdf
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        self.assertGreaterEqual(len(reader.pages), 1)
        page1_text = reader.pages[0].extract_text()
        self.assertIn("Alice Johnson", page1_text)
        self.assertIn("85.0%", page1_text)
        # Check Candidate Dossier on page 2
        page2_text = reader.pages[1].extract_text()
        self.assertIn("ALICE JOHNSON", page2_text)
        self.assertIn("Python Backend", page2_text)

    def test_empty_reports_handling(self):
        """Verify helper serializers handle empty lists cleanly without raising errors."""
        self.assertEqual(reports_to_json([]), "[]")
        self.assertEqual(len(reports_to_csv([]).strip().split("\n")), 1)  # Only header
        self.assertIn("AI Resume Screening", reports_to_markdown([]))


if __name__ == "__main__":
    unittest.main()
