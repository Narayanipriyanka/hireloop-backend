import hashlib
from pathlib import Path
from typing import List, Optional, Union, BinaryIO
from pydantic import BaseModel, Field
import pypdf
import docx

class DocumentPage(BaseModel):
    """Represents a single page or section of text extracted from a document."""
    text: str = Field(description="Extracted raw text content")
    page_number: int = Field(description="1-based page number or section index")
    source_filename: str = Field(description="Original file name")

class LoadedDocument(BaseModel):
    """Complete representation of an ingested document."""
    source_filename: str = Field(description="Original file name")
    file_type: str = Field(description="File extension or type (pdf, docx, txt)")
    content_hash: str = Field(description="SHA-256 hash of document content for duplicate detection")
    pages: List[DocumentPage] = Field(default_factory=list, description="Extracted pages with metadata")
    total_pages: int = Field(default=0, description="Total number of pages extracted")
    error: Optional[str] = Field(default=None, description="Error message if loading failed or corrupted")


class DocumentLoader:
    """
    Local document loader supporting PDF (pypdf), Word (python-docx), and Plain Text (txt).
    Preserves exact page numbering, source filenames, and content hashes without OCR.
    """

    @staticmethod
    def compute_sha256(content_bytes: bytes) -> str:
        """Compute SHA-256 hash of raw file bytes for reliable duplicate detection."""
        return hashlib.sha256(content_bytes).hexdigest()

    @classmethod
    def load_from_path(cls, file_path: Union[str, Path]) -> LoadedDocument:
        """Load and extract text from a physical file path."""
        path = Path(file_path)
        if not path.exists():
            return LoadedDocument(
                source_filename=path.name,
                file_type=path.suffix.lower().lstrip("."),
                content_hash="",
                error=f"File not found: {path}"
            )
        try:
            content_bytes = path.read_bytes()
            return cls.load_from_bytes(content_bytes, filename=path.name)
        except Exception as e:
            return LoadedDocument(
                source_filename=path.name,
                file_type=path.suffix.lower().lstrip("."),
                content_hash="",
                error=f"Failed to read file: {str(e)}"
            )

    @classmethod
    def load_from_bytes(cls, content_bytes: bytes, filename: str) -> LoadedDocument:
        """Load and extract text from in-memory bytes (useful for file uploads e.g. Streamlit)."""
        filename_lower = filename.lower()
        content_hash = cls.compute_sha256(content_bytes) if content_bytes else ""

        if not content_bytes or len(content_bytes.strip()) == 0:
            return LoadedDocument(
                source_filename=filename,
                file_type=Path(filename).suffix.lower().lstrip("."),
                content_hash=content_hash,
                error="File is empty"
            )

        if filename_lower.endswith(".pdf"):
            return cls._load_pdf(content_bytes, filename, content_hash)
        elif filename_lower.endswith(".docx"):
            return cls._load_docx(content_bytes, filename, content_hash)
        elif filename_lower.endswith(".txt"):
            return cls._load_txt(content_bytes, filename, content_hash)
        else:
            return LoadedDocument(
                source_filename=filename,
                file_type=Path(filename).suffix.lower().lstrip("."),
                content_hash=content_hash,
                error=f"Unsupported file format: {Path(filename).suffix}"
            )

    @classmethod
    def _load_pdf(cls, content_bytes: bytes, filename: str, content_hash: str) -> LoadedDocument:
        pages: List[DocumentPage] = []
        try:
            import io
            # strict=False allows recovery of minor syntax issues without entering endless loops
            reader = pypdf.PdfReader(io.BytesIO(content_bytes), strict=False)

            if reader.is_encrypted:
                try:
                    # Attempt decrypt with empty password if standard
                    reader.decrypt("")
                except Exception:
                    return LoadedDocument(
                        source_filename=filename,
                        file_type="pdf",
                        content_hash=content_hash,
                        error="File is password-protected or encrypted"
                    )

            if len(reader.pages) == 0:
                return LoadedDocument(
                    source_filename=filename,
                    file_type="pdf",
                    content_hash=content_hash,
                    error="PDF contains no pages"
                )

            for idx, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                except Exception as ex:
                    page_text = ""
                pages.append(DocumentPage(
                    text=page_text.strip(),
                    page_number=idx,
                    source_filename=filename
                ))

            return LoadedDocument(
                source_filename=filename,
                file_type="pdf",
                content_hash=content_hash,
                pages=pages,
                total_pages=len(pages)
            )
        except Exception as e:
            return LoadedDocument(
                source_filename=filename,
                file_type="pdf",
                content_hash=content_hash,
                error=f"Corrupted or invalid PDF: {str(e)}"
            )

    @classmethod
    def _load_docx(cls, content_bytes: bytes, filename: str, content_hash: str) -> LoadedDocument:
        try:
            import io
            doc = docx.Document(io.BytesIO(content_bytes))
            
            # Extract paragraphs and table content
            text_parts: List[str] = []
            for p in doc.paragraphs:
                clean_p = p.text.strip()
                if clean_p:
                    text_parts.append(clean_p)
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        text_parts.append(row_text)

            combined_text = "\n".join(text_parts).strip()
            
            # DOCX does not have fixed physical page breaks; treat as single cohesive page (Page 1)
            page = DocumentPage(
                text=combined_text,
                page_number=1,
                source_filename=filename
            )
            return LoadedDocument(
                source_filename=filename,
                file_type="docx",
                content_hash=content_hash,
                pages=[page],
                total_pages=1
            )
        except Exception as e:
            return LoadedDocument(
                source_filename=filename,
                file_type="docx",
                content_hash=content_hash,
                error=f"Corrupted or invalid DOCX: {str(e)}"
            )

    @classmethod
    def _load_txt(cls, content_bytes: bytes, filename: str, content_hash: str) -> LoadedDocument:
        try:
            # Try utf-8 first, fallback to latin-1
            try:
                text = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = content_bytes.decode("latin-1", errors="replace")

            page = DocumentPage(
                text=text.strip(),
                page_number=1,
                source_filename=filename
            )
            return LoadedDocument(
                source_filename=filename,
                file_type="txt",
                content_hash=content_hash,
                pages=[page],
                total_pages=1
            )
        except Exception as e:
            return LoadedDocument(
                source_filename=filename,
                file_type="txt",
                content_hash=content_hash,
                error=f"Failed to read TXT file: {str(e)}"
            )

