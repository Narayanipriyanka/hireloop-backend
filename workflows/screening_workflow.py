import datetime
from typing import Dict, Any, List, Optional

# Load pure-python compatibility shims before importing langgraph
import utils.compat  # noqa: F401
from langgraph.graph import StateGraph, START, END

from workflows.screening_state import ScreeningState
from schemas.job_schema import JobDescription
from schemas.candidate_schema import CandidateProfile
from schemas.evaluation_schema import CandidateEvaluationReport, ScoreBreakdown
from agents.resume_agent import ResumeExtractionAgent
from agents.job_agent import JobRequirementAgent
from agents.matching_agent import CandidateMatchingAgent, MatchingResult
from agents.evaluation_agent import EvaluationReviewAgent
from rag.embedding_service import EmbeddingService
from rag.vector_store import VectorStore
from rag.retriever import ResumeRetriever
from ingestion.chunking import ResumeChunker


class ScreeningWorkflow:
    """
    LangGraph Multi-Agent StateGraph Workflow for Resume Screening & Evaluation.
    Orchestrates:
    1. JobRequirementAgent (executes exactly once)
    2. Per-candidate pipeline:
       a. ResumeExtractionAgent (extracts profile)
       b. Vector Indexing (stores candidate's chunks into ChromaDB)
       c. CandidateMatchingAgent (retrieves candidate-isolated evidence & matches)
       d. EvaluationReviewAgent (synthesizes evidence into transparent scorecards)
    3. Loop condition: checks if more candidates remain, else routes to END.
    """

    def __init__(
        self,
        job_agent: JobRequirementAgent,
        resume_agent: ResumeExtractionAgent,
        matching_agent: CandidateMatchingAgent,
        evaluation_agent: EvaluationReviewAgent,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        chunker: Optional[ResumeChunker] = None,
    ):
        self.job_agent = job_agent
        self.resume_agent = resume_agent
        self.matching_agent = matching_agent
        self.evaluation_agent = evaluation_agent
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.chunker = chunker or ResumeChunker()

        # Build and compile the LangGraph workflow
        self.app = self._build_graph()

    def _log(self, state: ScreeningState, message: str) -> None:
        """Helper to append timestamped operational log."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        state["execution_logs"].append(f"[{timestamp}] {message}")

    # ==================== WORKFLOW NODES ====================

    def analyze_job_description(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 1: Analyze Job Description once at start of workflow."""
        self._log(state, "Node: analyze_job_description - Starting Job Description Analysis.")
        jd_text = state.get("job_description_text", "").strip()

        if not jd_text:
            err = "Job description text is empty."
            state["errors"].setdefault("global", []).append(err)
            self._log(state, f"Error: {err}")
            return {
                "job_description": JobDescription(job_title="Unknown Role"),
                "processing_status": "JD_ANALYSIS_FAILED",
                "execution_logs": state["execution_logs"],
                "errors": state["errors"]
            }

        try:
            jd = self.job_agent.analyze(jd_text)
            self._log(
                state,
                f"Job Analyzed: '{jd.job_title}' with {len(jd.mandatory_requirements)} mandatory and {len(jd.optional_requirements)} optional requirements."
            )
            return {
                "job_description": jd,
                "processing_status": "JD_ANALYZED",
                "execution_logs": state["execution_logs"]
            }
        except Exception as e:
            err = f"Failed to analyze job description: {str(e)}"
            state["errors"].setdefault("global", []).append(err)
            self._log(state, f"Error: {err}")
            return {
                "job_description": JobDescription(job_title="Unspecified Role"),
                "processing_status": "JD_ANALYSIS_FAILED",
                "execution_logs": state["execution_logs"],
                "errors": state["errors"]
            }

    def select_candidate(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 2: Selects the current candidate document from list."""
        idx = state["current_candidate_index"]
        candidates = state.get("resume_documents", [])

        if idx < len(candidates):
            candidate_doc = candidates[idx]
            cid = candidate_doc.candidate_id
            self._log(state, f"Node: select_candidate - Processing candidate [{idx + 1}/{len(candidates)}] (ID: {cid}, File: {candidate_doc.source_filename})")
            return {
                "current_candidate_id": cid,
                "processing_status": f"PROCESSING_CANDIDATE_{cid}",
                "execution_logs": state["execution_logs"]
            }
        else:
            self._log(state, "Node: select_candidate - All candidates processed.")
            return {
                "current_candidate_id": None,
                "processing_status": "ALL_CANDIDATES_PROCESSED",
                "execution_logs": state["execution_logs"]
            }

    def extract_candidate_info(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 3: Extracts candidate qualifications using ResumeExtractionAgent."""
        cid = state["current_candidate_id"]
        idx = state["current_candidate_index"]
        candidate_doc = state["resume_documents"][idx]

        self._log(state, f"Node: extract_candidate_info - Running ResumeExtractionAgent for {cid}...")
        try:
            profile = self.resume_agent.extract(candidate_doc)
            cand_profiles = dict(state.get("candidate_profiles", {}))
            cand_profiles[cid] = profile

            name = profile.contact_info.full_name or "Unknown"
            self._log(state, f"Candidate Profile Extracted: Name='{name}', Skills found: {len(profile.skills)}")
            return {
                "candidate_profiles": cand_profiles,
                "execution_logs": state["execution_logs"]
            }
        except Exception as e:
            err = f"Failed extracting resume for {cid}: {str(e)}"
            state["errors"].setdefault(cid, []).append(err)
            self._log(state, f"Error: {err}")
            # Use empty profile fallback
            cand_profiles = dict(state.get("candidate_profiles", {}))
            cand_profiles[cid] = CandidateProfile()
            return {
                "candidate_profiles": cand_profiles,
                "errors": state["errors"],
                "execution_logs": state["execution_logs"]
            }

    def index_resume_chunks(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 4: Chunks and indexes candidate resume in ChromaDB for isolated RAG."""
        cid = state["current_candidate_id"]
        idx = state["current_candidate_index"]
        candidate_doc = state["resume_documents"][idx]

        self._log(state, f"Node: index_resume_chunks - Indexing chunks into ChromaDB for {cid}...")
        try:
            chunks = self.chunker.chunk_document(candidate_doc)
            if chunks:
                texts = [c.text for c in chunks]
                embeddings = self.embedding_service.embed_batch(texts)
                inserted = self.vector_store.add_chunks(
                    chunks=chunks,
                    embeddings=embeddings,
                    content_hash=candidate_doc.content_hash
                )
                self._log(state, f"ChromaDB Indexing: {inserted} chunks stored with candidate_id='{cid}'.")
            else:
                self._log(state, f"Warning: No text chunks extracted from resume for {cid}.")
        except Exception as e:
            err = f"Failed indexing chunks for candidate {cid}: {str(e)}"
            state["errors"].setdefault(cid, []).append(err)
            self._log(state, f"Error: {err}")

        return {
            "errors": state["errors"],
            "execution_logs": state["execution_logs"]
        }

    def match_candidate(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 5: Runs CandidateMatchingAgent with candidate-specific RAG filtering."""
        cid = state["current_candidate_id"]
        profile = state["candidate_profiles"].get(cid, CandidateProfile())
        jd = state["job_description"]

        self._log(state, f"Node: match_candidate - Running CandidateMatchingAgent for {cid}...")
        try:
            match_res = self.matching_agent.match_candidate(
                candidate_id=cid,
                profile=profile,
                job_desc=jd
            )
            matching_results = dict(state.get("matching_results", {}))
            matching_results[cid] = match_res

            self._log(
                state,
                f"Matching Complete for {cid}: Matched={len(match_res.matched_requirements)}, "
                f"Partial={len(match_res.partially_matched_requirements)}, "
                f"Missing={len(match_res.missing_requirements)}, "
                f"Unverified={len(match_res.unverified_requirements)}"
            )
            return {
                "matching_results": matching_results,
                "execution_logs": state["execution_logs"]
            }
        except Exception as e:
            err = f"Failed matching candidate {cid}: {str(e)}"
            state["errors"].setdefault(cid, []).append(err)
            self._log(state, f"Error: {err}")
            fallback_match = MatchingResult(candidate_id=cid)
            matching_results = dict(state.get("matching_results", {}))
            matching_results[cid] = fallback_match
            return {
                "matching_results": matching_results,
                "errors": state["errors"],
                "execution_logs": state["execution_logs"]
            }

    def evaluate_candidate(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 6: Runs EvaluationReviewAgent to synthesize objective decision-support report."""
        cid = state["current_candidate_id"]
        idx = state["current_candidate_index"]
        candidate_doc = state["resume_documents"][idx] if idx < len(state.get("resume_documents", [])) else None
        source_fn = candidate_doc.source_filename if candidate_doc else None

        profile = state["candidate_profiles"].get(cid, CandidateProfile())
        jd = state["job_description"]
        match_res = state["matching_results"].get(cid, MatchingResult(candidate_id=cid))

        self._log(state, f"Node: evaluate_candidate - Running EvaluationReviewAgent for {cid}...")
        try:
            report = self.evaluation_agent.evaluate(
                candidate_id=cid,
                profile=profile,
                job_desc=jd,
                matching_result=match_res,
                source_filename=source_fn
            )
            reports = list(state.get("evaluation_reports", []))
            reports.append(report)

            self._log(
                state,
                f"Evaluation Completed for {cid}: Overall Match Score = {report.scores.overall_match_score}%."
            )
            return {
                "evaluation_reports": reports,
                "execution_logs": state["execution_logs"]
            }
        except Exception as e:
            err = f"Failed evaluating candidate {cid}: {str(e)}"
            state["errors"].setdefault(cid, []).append(err)
            self._log(state, f"Error: {err}")

            # Produce fallback report
            fallback_report = CandidateEvaluationReport(
                candidate_id=cid,
                source_filename=source_fn,
                candidate_name=profile.contact_info.full_name or cid,
                job_title=jd.job_title if jd else "Unknown",
                scores=ScoreBreakdown(),
                summary=f"Evaluation failed due to processing error: {str(e)}"
            )
            reports = list(state.get("evaluation_reports", []))
            reports.append(fallback_report)
            return {
                "evaluation_reports": reports,
                "errors": state["errors"],
                "execution_logs": state["execution_logs"]
            }

    def advance_candidate(self, state: ScreeningState) -> Dict[str, Any]:
        """Node 7: Advances candidate index counter to move to the next resume."""
        next_idx = state["current_candidate_index"] + 1
        self._log(state, f"Node: advance_candidate - Completed candidate index {state['current_candidate_index']}. Advancing to index {next_idx}.")
        return {
            "current_candidate_index": next_idx,
            "execution_logs": state["execution_logs"]
        }

    # ==================== ROUTING LOGIC ====================

    def should_continue_candidates(self, state: ScreeningState) -> str:
        """
        Conditional Edge:
        If current_candidate_index < total resumes, proceed to candidate pipeline.
        Otherwise, terminate workflow at END.
        Guarantees termination without infinite loops.
        """
        idx = state["current_candidate_index"]
        total = len(state.get("resume_documents", []))
        if idx < total:
            return "process_candidate"
        return "end_workflow"

    # ==================== BUILD STATE GRAPH ====================

    def _build_graph(self):
        builder = StateGraph(ScreeningState)

        # Register Nodes
        builder.add_node("analyze_job_description", self.analyze_job_description)
        builder.add_node("select_candidate", self.select_candidate)
        builder.add_node("extract_candidate_info", self.extract_candidate_info)
        builder.add_node("index_resume_chunks", self.index_resume_chunks)
        builder.add_node("match_candidate", self.match_candidate)
        builder.add_node("evaluate_candidate", self.evaluate_candidate)
        builder.add_node("advance_candidate", self.advance_candidate)

        # Edges
        # START -> analyze_job_description
        builder.add_edge(START, "analyze_job_description")

        # After JD analysis, check if any candidates to process
        builder.add_conditional_edges(
            "analyze_job_description",
            self.should_continue_candidates,
            {
                "process_candidate": "select_candidate",
                "end_workflow": END
            }
        )

        # Per-candidate pipeline sequence
        builder.add_edge("select_candidate", "extract_candidate_info")
        builder.add_edge("extract_candidate_info", "index_resume_chunks")
        builder.add_edge("index_resume_chunks", "match_candidate")
        builder.add_edge("match_candidate", "evaluate_candidate")
        builder.add_edge("evaluate_candidate", "advance_candidate")

        # After advancing candidate, check loop condition
        builder.add_conditional_edges(
            "advance_candidate",
            self.should_continue_candidates,
            {
                "process_candidate": "select_candidate",
                "end_workflow": END
            }
        )

        return builder.compile()

    def run(self, job_description_text: str, resume_documents: List[ResumeDocument]) -> ScreeningState:
        """Executes the compiled workflow end-to-end on provided inputs."""
        initial_state: ScreeningState = {
            "job_description_text": job_description_text,
            "resume_documents": resume_documents,
            "job_description": None,
            "current_candidate_index": 0,
            "current_candidate_id": None,
            "candidate_profiles": {},
            "matching_results": {},
            "evaluation_reports": [],
            "processing_status": "INITIALIZED",
            "errors": {},
            "execution_logs": []
        }
        return self.app.invoke(initial_state)
