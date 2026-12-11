import uuid
from pathlib import Path
from typing import List, Dict, Optional, Set, Union
from pydantic import BaseModel, Field

from ingestion.document_loader import DocumentLoader, LoadedDocument, DocumentPage

class ResumeDocument(BaseModel):
    """
    Structured container for a single candidate's ingested resume.
    Ensures candidate identity is tied to an explicit candidate_id rather than filename.
    """
    candidate_id: str = Field(description="Unique identifier generated for this candidate")
    source_filename: str = Field(description="Original filename uploaded")
    content_hash: str = Field(description="SHA-256 hash of document content")
    pages: List[DocumentPage] = Field(default_factory=list, description="Extracted pages with numbers")
    raw_text: str = Field(description="Full text concatenated across all pages")
    error: Optional[str] = Field(default=None, description="Loading or parsing error message if any")

class IngestionSession(BaseModel):
    """Session tracker to prevent duplicate document processing."""
    seen_hashes: Set[str] = Field(default_factory=set, description="Set of processed SHA-256 document hashes")
    resumes: List[ResumeDocument] = Field(default_factory=list, description="Ingested resume documents")
    duplicates_skipped: int = Field(default=0, description="Count of duplicate documents skipped")

class ResumeParser:
    """
    Parses and tracks multiple resume documents.
    Generates isolated candidate IDs, maintains duplicate suppression,
    and isolates candidate content cleanly.
    """

    def __init__(self):
        self.session = IngestionSession()

    def reset_session(self) -> None:
        """Clear active session state for a new screening batch."""
        self.session = IngestionSession()

    def parse_single_resume(
        self,
        content: Union[str, Path, bytes],
        filename: str,
        candidate_id: Optional[str] = None
    ) -> Optional[ResumeDocument]:
        """
        Parses a single resume from path or bytes.
        Returns None if document is a duplicate already processed in this session.
        """
        if isinstance(content, (str, Path)):
            doc = DocumentLoader.load_from_path(content)
        elif isinstance(content, bytes):
            doc = DocumentLoader.load_from_bytes(content, filename)
        else:
            raise ValueError("Content must be a file path or raw bytes.")

        # Check duplicate by content hash
        if doc.content_hash and doc.content_hash in self.session.seen_hashes:
            self.session.duplicates_skipped += 1
            return None

        if doc.content_hash:
            self.session.seen_hashes.add(doc.content_hash)

        # Generate unique candidate_id if not provided
        # Do not assume filename is candidate's name
        assigned_id = candidate_id or f"cand_{uuid.uuid4().hex[:10]}"

        # Concatenate raw text
        full_text = "\n\n".join(p.text for p in doc.pages if p.text).strip()

        resume_doc = ResumeDocument(
            candidate_id=assigned_id,
            source_filename=doc.source_filename,
            content_hash=doc.content_hash,
            pages=doc.pages,
            raw_text=full_text,
            error=doc.error
        )

        self.session.resumes.append(resume_doc)
        return resume_doc

    def parse_multiple_resumes(
        self,
        file_items: List[Dict[str, Union[bytes, str, Path]]]
    ) -> List[ResumeDocument]:
        """
        Parses multiple resume files.
        Each item is expected to have 'content' and 'filename', optional 'candidate_id'.
        """
        parsed_list: List[ResumeDocument] = []
        for item in file_items:
            content = item.get("content")
            filename = str(item.get("filename", "unknown_document"))
            cid = item.get("candidate_id")

            result = self.parse_single_resume(content=content, filename=filename, candidate_id=cid)
            if result is not None:
                parsed_list.append(result)
        return parsed_list

    @staticmethod
    def load_job_description(
        content: Union[str, Path, bytes],
        filename: str = "job_description.txt"
    ) -> str:
        """
        Extracts raw job description text from PDF, DOCX, or TXT.
        Kept strictly separate from candidate resumes.
        """
        if isinstance(content, (str, Path)):
            doc = DocumentLoader.load_from_path(content)
        elif isinstance(content, bytes):
            doc = DocumentLoader.load_from_bytes(content, filename)
        else:
            raise ValueError("Content must be a file path or raw bytes.")

        if doc.error:
            raise ValueError(f"Failed to load Job Description: {doc.error}")

        jd_text = "\n\n".join(p.text for p in doc.pages if p.text).strip()
        return jd_text

