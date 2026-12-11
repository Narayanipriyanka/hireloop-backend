from typing import List, Optional
from pydantic import BaseModel, Field

from config.settings import settings
from ingestion.resume_parser import ResumeDocument
from ingestion.document_loader import DocumentPage

class ResumeChunk(BaseModel):
    """
    Individual text chunk prepared for vector embedding.
    Preserves candidate isolation and precise page citations.
    """
    chunk_id: str = Field(description="Unique identifier for this chunk (e.g., 'cand_123_p1_c0')")
    candidate_id: str = Field(description="Unique candidate identifier - ensures strict isolation")
    source_filename: str = Field(description="Original resume filename")
    page_number: int = Field(description="Primary page number from which chunk originated")
    page_numbers: List[int] = Field(
        default_factory=list,
        description="List of all page numbers spanned if chunk crossed page boundaries"
    )
    text: str = Field(description="Clean chunk text content")
    start_char_idx: int = Field(default=0, description="Start index in document text")
    end_char_idx: int = Field(default=0, description="End index in document text")


class ResumeChunker:
    """
    Splits resume documents into structured chunks.
    Reads chunk_size and chunk_overlap from config.settings.
    Guarantees that content from different candidates is never mixed into one chunk.
    """

    def __init__(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")

    def chunk_document(self, resume_doc: ResumeDocument) -> List[ResumeChunk]:
        """
        Chunks an individual resume document page by page to guarantee accurate page citations.
        When text within a page exceeds chunk_size, sliding window chunking is performed.
        """
        chunks: List[ResumeChunk] = []
        step = self.chunk_size - self.chunk_overlap

        for page in resume_doc.pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            # If page text fits in a single chunk
            if len(page_text) <= self.chunk_size:
                c_id = f"{resume_doc.candidate_id}_p{page.page_number}_c0"
                chunks.append(ResumeChunk(
                    chunk_id=c_id,
                    candidate_id=resume_doc.candidate_id,
                    source_filename=resume_doc.source_filename,
                    page_number=page.page_number,
                    page_numbers=[page.page_number],
                    text=page_text,
                    start_char_idx=0,
                    end_char_idx=len(page_text)
                ))
                continue

            # Sliding window chunking on page text
            c_idx = 0
            start = 0
            while start < len(page_text):
                end = min(start + self.chunk_size, len(page_text))
                chunk_slice = page_text[start:end].strip()

                if chunk_slice:
                    c_id = f"{resume_doc.candidate_id}_p{page.page_number}_c{c_idx}"
                    chunks.append(ResumeChunk(
                        chunk_id=c_id,
                        candidate_id=resume_doc.candidate_id,
                        source_filename=resume_doc.source_filename,
                        page_number=page.page_number,
                        page_numbers=[page.page_number],
                        text=chunk_slice,
                        start_char_idx=start,
                        end_char_idx=end
                    ))
                    c_idx += 1

                if end == len(page_text):
                    break
                start += step

        return chunks

    def chunk_resumes(self, resumes: List[ResumeDocument]) -> List[ResumeChunk]:
        """
        Processes a collection of resumes.
        Ensures each candidate's chunks are independently processed without cross-contamination.
        """
        all_chunks: List[ResumeChunk] = []
        for resume in resumes:
            all_chunks.extend(self.chunk_document(resume))
        return all_chunks

