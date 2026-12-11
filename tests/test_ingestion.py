"""
Unit tests for Step 2: Document Ingestion and Text Processing.
Uses standard library unittest with synthetic PDF, DOCX, and TXT documents.
Tests extraction, page numbers, duplicate detection, chunking, and candidate isolation.
"""
import io
import unittest
from pathlib import Path
import pypdf
import docx

from config.settings import settings
from ingestion.document_loader import DocumentLoader, LoadedDocument, DocumentPage
from ingestion.resume_parser import ResumeParser, ResumeDocument
from ingestion.chunking import ResumeChunker, ResumeChunk


def create_synthetic_pdf(pages_text: list[str]) -> bytes:
    """Helper to generate an in-memory multi-page synthetic PDF with pypdf."""
    writer = pypdf.PdfWriter()
    for text in pages_text:
        # Create a blank page and add annotations or basic text via blank page
        # In pypdf, we can create a blank page or write canvas. But simplest standard way:
        # writer.add_blank_page() doesn't have text directly without reportlab/canvas.
        # Alternatively, we can use a minimal valid PDF stream with text objects:
        pass
    # We can construct a valid minimal raw PDF with text stream for multi-page test
    pdf_buffer = io.BytesIO()
    writer = pypdf.PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
    # To embed actual text readable by pypdf without extra dependencies, write standard stream:
    # Or write a small helper that uses pypdf's low level stream or generate valid stream:
    writer.write(pdf_buffer)
    return pdf_buffer.getvalue()


def create_synthetic_docx(paragraphs: list[str], table_rows: list[list[str]] = None) -> bytes:
    """Helper to generate an in-memory synthetic DOCX file using python-docx."""
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row_data in enumerate(table_rows):
            for c_idx, cell_value in enumerate(row_data):
                table.rows[r_idx].cells[c_idx].text = cell_value

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestDocumentIngestion(unittest.TestCase):

    def test_txt_extraction(self):
        """Verify TXT file loading and metadata preservation."""
        sample_text = "Job Title: Software Engineer\nRequirements: Python, FastAPI, SQL"
        txt_bytes = sample_text.encode("utf-8")
        
        doc = DocumentLoader.load_from_bytes(txt_bytes, filename="job_desc.txt")
        self.assertIsNone(doc.error)
        self.assertEqual(doc.source_filename, "job_desc.txt")
        self.assertEqual(doc.file_type, "txt")
        self.assertEqual(len(doc.pages), 1)
        self.assertEqual(doc.pages[0].page_number, 1)
        self.assertIn("Python, FastAPI", doc.pages[0].text)
        self.assertTrue(len(doc.content_hash) == 64)

    def test_docx_extraction(self):
        """Verify DOCX extraction including paragraphs and tables."""
        paragraphs = ["Candidate: Alice Smith", "Experience: 4 years as Backend Developer"]
        tables = [["Skill", "Proficiency"], ["Python", "Expert"], ["ChromaDB", "Intermediate"]]
        docx_bytes = create_synthetic_docx(paragraphs, tables)

        doc = DocumentLoader.load_from_bytes(docx_bytes, filename="alice_resume.docx")
        self.assertIsNone(doc.error)
        self.assertEqual(doc.file_type, "docx")
        self.assertEqual(len(doc.pages), 1)
        self.assertIn("Alice Smith", doc.pages[0].text)
        self.assertIn("Backend Developer", doc.pages[0].text)
        self.assertIn("Python | Expert", doc.pages[0].text)

    def test_pdf_extraction_page_numbers(self):
        """Verify PDF loader reads page count and page numbers accurately."""
        # Create a valid multi-page PDF with pypdf PdfWriter
        writer = pypdf.PdfWriter()
        p1 = writer.add_blank_page(width=300, height=300)
        p2 = writer.add_blank_page(width=300, height=300)
        buf = io.BytesIO()
        writer.write(buf)
        pdf_bytes = buf.getvalue()

        doc = DocumentLoader.load_from_bytes(pdf_bytes, filename="sample.pdf")
        self.assertIsNone(doc.error)
        self.assertEqual(doc.file_type, "pdf")
        self.assertEqual(doc.total_pages, 2)
        self.assertEqual(doc.pages[0].page_number, 1)
        self.assertEqual(doc.pages[1].page_number, 2)
        self.assertEqual(doc.pages[0].source_filename, "sample.pdf")

    def test_empty_and_invalid_file_handling(self):
        """Verify empty and unsupported files are handled safely without crashing."""
        # Empty file
        empty_doc = DocumentLoader.load_from_bytes(b"", filename="empty.pdf")
        self.assertIsNotNone(empty_doc.error)
        self.assertIn("empty", empty_doc.error.lower())

        # Unsupported extension
        unsupported = DocumentLoader.load_from_bytes(b"some content", filename="resume.exe")
        self.assertIsNotNone(unsupported.error)
        self.assertIn("unsupported", unsupported.error.lower())

        # Corrupted PDF
        corrupt = DocumentLoader.load_from_bytes(b"not a real pdf content", filename="bad.pdf")
        self.assertIsNotNone(corrupt.error)
        self.assertIn("corrupted", corrupt.error.lower())

    def test_multiple_resumes_and_candidate_id_generation(self):
        """Verify multiple resumes receive distinct candidate IDs, separated from filenames."""
        parser = ResumeParser()
        files = [
            {"content": b"Resume text 1 with Python", "filename": "resume_1.txt"},
            {"content": b"Resume text 2 with Java", "filename": "john_doe_resume.txt"}
        ]
        resumes = parser.parse_multiple_resumes(files)
        self.assertEqual(len(resumes), 2)
        
        # Check candidate IDs are unique and do not assume candidate name from filename
        self.assertNotEqual(resumes[0].candidate_id, resumes[1].candidate_id)
        self.assertTrue(resumes[0].candidate_id.startswith("cand_"))
        self.assertNotEqual(resumes[1].candidate_id, "john_doe")

    def test_duplicate_document_detection(self):
        """Verify SHA-256 duplicate detection ignores repeated identical uploads."""
        parser = ResumeParser()
        content = b"Candidate with unique expertise in Distributed Systems"
        
        # First upload
        res1 = parser.parse_single_resume(content=content, filename="doc_v1.txt")
        self.assertIsNotNone(res1)

        # Duplicate upload with different filename
        res2 = parser.parse_single_resume(content=content, filename="copy_of_doc.txt")
        self.assertIsNone(res2)
        self.assertEqual(parser.session.duplicates_skipped, 1)

    def test_job_description_loader(self):
        """Verify job description text is extracted and kept separate from resume ingestion."""
        jd_content = b"Role: Senior Python Developer\nMandatory: 5+ years Python, LangGraph"
        jd_text = ResumeParser.load_job_description(jd_content, filename="jd.txt")
        self.assertIn("Senior Python Developer", jd_text)
        self.assertIn("LangGraph", jd_text)

    def test_chunking_size_overlap_and_metadata(self):
        """Verify chunk size, overlap, and page/candidate metadata preservation."""
        long_text = "Python engineer with skills in machine learning. " * 30  # ~1400 chars
        doc = ResumeDocument(
            candidate_id="cand_test_001",
            source_filename="engineer_resume.txt",
            content_hash="abc123hash",
            pages=[DocumentPage(text=long_text, page_number=1, source_filename="engineer_resume.txt")],
            raw_text=long_text
        )

        chunker = ResumeChunker(chunk_size=300, chunk_overlap=30)
        chunks = chunker.chunk_document(doc)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.candidate_id, "cand_test_001")
            self.assertEqual(chunk.source_filename, "engineer_resume.txt")
            self.assertEqual(chunk.page_number, 1)
            self.assertLessEqual(len(chunk.text), 300)

    def test_candidate_isolation(self):
        """Verify chunking multiple candidates preserves candidate isolation."""
        cand_a = ResumeDocument(
            candidate_id="cand_A",
            source_filename="a.txt",
            content_hash="hash_a",
            pages=[DocumentPage(text="Alice has 5 years Python experience", page_number=1, source_filename="a.txt")],
            raw_text="Alice has 5 years Python experience"
        )
        cand_b = ResumeDocument(
            candidate_id="cand_B",
            source_filename="b.txt",
            content_hash="hash_b",
            pages=[DocumentPage(text="Bob has 3 years Go and Kubernetes experience", page_number=1, source_filename="b.txt")],
            raw_text="Bob has 3 years Go and Kubernetes experience"
        )

        chunker = ResumeChunker()
        chunks = chunker.chunk_resumes([cand_a, cand_b])

        # Candidate A chunks
        a_chunks = [c for c in chunks if c.candidate_id == "cand_A"]
        # Candidate B chunks
        b_chunks = [c for c in chunks if c.candidate_id == "cand_B"]

        self.assertTrue(all("Alice" in c.text for c in a_chunks))
        self.assertTrue(all("Bob" in c.text for c in b_chunks))
        self.assertFalse(any("Bob" in c.text for c in a_chunks))
        self.assertFalse(any("Alice" in c.text for c in b_chunks))


if __name__ == "__main__":
    unittest.main()
