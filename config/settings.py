import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Base Directory of the Project
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

class Settings(BaseModel):
    """
    Application configuration settings.
    Beginner-friendly and centralized for local execution.
    """
    # Ollama Local Service Configuration
    ollama_base_url: str = Field(
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        description="Local Ollama server API URL"
    )
    llm_model: str = Field(
        default=os.getenv("LLM_MODEL", "llama3.2:1b"),
        description="Local Ollama LLM model name for extraction and evaluation"
    )
    embedding_model: str = Field(
        default=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        description="Local Ollama embedding model name"
    )
    
    # ChromaDB Vector Storage Configuration
    chroma_db_dir: Path = Field(
        default=BASE_DIR / "data" / "chromadb",
        description="Path for local persistent ChromaDB storage"
    )

    # SQLite Recruitment Persistence Configuration
    sqlite_db_path: Path = Field(
        default=BASE_DIR / "data" / "recruitment.db",
        description="Path for local SQLite recruitment database"
    )
    
    # Document Ingestion & Chunking Parameters
    chunk_size: int = Field(
        default=500,
        description="Character count for text chunking"
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap between adjacent chunks to maintain context"
    )
    
    # RAG Retrieval Configuration
    retrieval_top_k: int = Field(
        default=3,
        description="Number of most relevant resume chunks to retrieve per query"
    )

    # LLM Inference Parameters (optimized for compact 1B models)
    temperature: float = Field(
        default=0.0,
        description="Deterministic output for structured extraction"
    )

# Global settings instance
settings = Settings()

# Ensure required local directories exist
settings.chroma_db_dir.mkdir(parents=True, exist_ok=True)

