"""
Live End-to-End Integration Test Script using Local Ollama and ChromaDB.
Runs the complete ScreeningService pipeline across:
- Job Description ingestion
- Alice (Strong match)
- Bob (Partial match)
- Charlie (Missing multiple mandatory requirements)
- Strict Candidate Isolation verification
- Performance timing
"""
import time
import tempfile
import shutil
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.screening_service import ScreeningService
from rag.vector_store import VectorStore
from rag.embedding_service import EmbeddingService
from services.llm_service import LLMService

def run_live_integration():
    temp_db_dir = tempfile.mkdtemp(prefix="live_e2e_")
    try:
        print("=== STEP 7: LIVE END-TO-END PIPELINE WITH OLLAMA ===")
        start_total = time.time()

        # 1. Initialize services pointing to fresh temporary ChromaDB
        emb_svc = EmbeddingService()
        v_store = VectorStore(persist_dir=temp_db_dir, collection_name="e2e_test_collection")
        llm_svc = LLMService()

        screening_svc = ScreeningService(
            llm_service=llm_svc,
            embedding_service=emb_svc,
            vector_store=v_store
        )

        # 2. Ingest synthetic dataset
        f_dir = Path("data/synthetic_dataset")
        jd_path = f_dir / "job_description.txt"

        resume_files = [
            {"filename": "alice_johnson_resume.docx", "content": (f_dir / "alice_johnson_resume.docx").read_bytes()},
            {"filename": "bob_smith_resume.pdf", "content": (f_dir / "bob_smith_resume.pdf").read_bytes()},
            {"filename": "charlie_davis_resume.txt", "content": (f_dir / "charlie_davis_resume.txt").read_bytes()}
        ]

        print(f"Starting screening for {len(resume_files)} resumes against {jd_path.name}...")
        result = screening_svc.screen_resumes(
            job_description_input=jd_path,
            resume_inputs=resume_files,
            jd_filename=jd_path.name
        )
        total_duration = time.time() - start_total

        print(f"\nTotal pipeline execution completed in {total_duration:.2f}s")
        print(f"Total candidates evaluated: {len(result.reports)}")
        print(f"Duplicates skipped: {result.duplicates_skipped}")
        print(f"Errors encountered: {result.errors}")

        print("\n=== EVALUATION REPORT SUMMARY ===")
        for r in result.reports:
            print(f"\nCandidate: {r.candidate_name} (Source: {r.source_filename})")
            print(f"Overall Match Score: {r.scores.overall_match_score}% (Mandatory: {r.scores.mandatory_score}%, Optional: {r.scores.optional_score}%)")
            print(f"Matched Requirements ({len(r.matched_requirements)}):")
            for m in r.matched_requirements:
                print(f"  - {m.requirement_name} [Confidence: {m.confidence_score*100:.0f}%] (Citations: {len(m.evidence)})")
                for ev in m.evidence:
                    clean_quote = ev.quote.replace('\n', ' ')[:75]
                    print(f"     Evidence: \"{clean_quote}...\" (p.{ev.page_number})")
            print(f"Missing Requirements ({len(r.missing_requirements)}): {r.missing_requirements}")
            print(f"Strengths: {r.strengths}")
            print(f"Interview Probe Questions: {r.areas_for_review}")

        # 3. Candidate Isolation Verification at the Vector Database Level
        print("\n=== 5. CANDIDATE ISOLATION VERIFICATION ===")
        report_cids = [r.candidate_id for r in result.reports if r.candidate_id]
        print(f"Candidate IDs in collection: {report_cids}")
        alice_id = next((r.candidate_id for r in result.reports if "Alice" in r.candidate_name), None)
        charlie_id = next((r.candidate_id for r in result.reports if "Charlie" in r.candidate_name), None)

        if alice_id and charlie_id:
            # Deliberately attempt cross-query: search for React/CSS with Alice's candidate_id filter
            cross_results = screening_svc.retriever.retrieve(
                query="React Next.js CSS",
                candidate_id=alice_id,
                top_k=5
            )
            print(f"Cross-query: Searching for Charlie's skill (React) with Alice's ID ('{alice_id}')...")
            print(f"Retrieved chunks count: {len(cross_results)}")
            for c in cross_results:
                assert c.candidate_id == alice_id, f"LEAKAGE DETECTED: Found chunk belonging to {c.candidate_id}!"
                print(f"  - Clean: Returned chunk belongs strictly to {c.candidate_id} (Text: {c.chunk_text[:50]}...)")
            print("CANDIDATE ISOLATION VERIFIED: Zero cross-candidate evidence leakage!")

        return result

    finally:
        shutil.rmtree(temp_db_dir, ignore_errors=True)

if __name__ == "__main__":
    run_live_integration()
