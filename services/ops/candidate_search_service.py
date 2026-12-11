"""
Candidate Search Service:
Combines parameterized SQLite filtering with existing ChromaDB ResumeRetriever
for semantic search, returning unique candidate_id records.
"""
from typing import Any, Dict, List, Optional

from rag.retriever import ResumeRetriever
from schemas.candidate_schema import CandidateProfile
from services.db_service import DatabaseService


class CandidateSearchService:
    def __init__(
        self,
        db_service: DatabaseService,
        retriever: Optional[ResumeRetriever] = None,
    ):
        self.db = db_service
        self.retriever = retriever

    @staticmethod
    def _row_to_summary(row: Any, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        profile = CandidateProfile.model_validate_json(row["profile_json"])
        item = {
            "candidate_id": row["candidate_id"],
            "full_name": row["full_name"] or profile.contact_info.full_name or "Unknown",
            "source_filename": row["source_filename"],
            "skills": profile.skills,
            "experience_count": len(profile.experience),
            "education_count": len(profile.education),
            "created_at": row["created_at"],
        }
        if extra:
            item.update(extra)
        return item

    def search_by_name(self, name: str) -> List[Dict[str, Any]]:
        clean = (name or "").strip()
        if not clean:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM candidates
                WHERE LOWER(COALESCE(full_name, '')) LIKE LOWER(?)
                ORDER BY created_at DESC;
                """,
                (f"%{clean}%",),
            ).fetchall()
            return [self._row_to_summary(r) for r in rows]

    def search_by_skills(self, skills: List[str], match_all: bool = True) -> List[Dict[str, Any]]:
        target_skills = [s.strip().lower() for s in skills if s and s.strip()]
        if not target_skills:
            return []
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM candidates ORDER BY created_at DESC;").fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            profile = CandidateProfile.model_validate_json(row["profile_json"])
            cand_skills_text = " ".join(profile.skills).lower()
            if match_all:
                matched = all(t in cand_skills_text for t in target_skills)
            else:
                matched = any(t in cand_skills_text for t in target_skills)
            if matched:
                results.append(self._row_to_summary(row))
        return results

    def search_by_experience(self, keyword: str) -> List[Dict[str, Any]]:
        clean = (keyword or "").strip().lower()
        if not clean:
            return []
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM candidates ORDER BY created_at DESC;").fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            profile = CandidateProfile.model_validate_json(row["profile_json"])
            exp_text = " ".join(
                f"{e.title} {e.company} {' '.join(e.responsibilities)}"
                for e in profile.experience
            ).lower()
            if clean in exp_text:
                results.append(self._row_to_summary(row))
        return results

    def search_by_score(self, min_score: float, max_score: float = 100.0) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.*, MAX(e.overall_match_score) AS best_score
                FROM candidates c
                JOIN evaluations e ON c.candidate_id = e.candidate_id
                GROUP BY c.candidate_id
                HAVING best_score >= ? AND best_score <= ?
                ORDER BY best_score DESC;
                """,
                (float(min_score), float(max_score)),
            ).fetchall()
            return [self._row_to_summary(r, {"best_score": round(float(r["best_score"]), 2)}) for r in rows]

    def search_by_job(self, job_id: str) -> List[Dict[str, Any]]:
        clean_id = (job_id or "").strip()
        if not clean_id:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.*, MAX(e.overall_match_score) AS best_score
                FROM candidates c
                JOIN evaluations e ON c.candidate_id = e.candidate_id
                WHERE e.job_id = ?
                GROUP BY c.candidate_id
                ORDER BY best_score DESC;
                """,
                (clean_id,),
            ).fetchall()
            return [self._row_to_summary(r, {"best_score": round(float(r["best_score"]), 2)}) for r in rows]

    def semantic_search(
        self,
        query: str,
        candidate_id: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if self.retriever is None:
            return []
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        try:
            chunks = self.retriever.retrieve(query=clean_query, candidate_id=candidate_id, top_k=top_k)
        except Exception:
            chunks = []

        if not chunks:
            # Hybrid fallback: deterministic SQL filter when vector search is unavailable
            rows = self.db.filter_candidates(skills=[w for w in clean_query.split() if len(w) >= 3][:3])
            return [self._row_to_summary(r, {"match_source": "sql_filter"}) for r in rows[:top_k]]

        results: List[Dict[str, Any]] = []
        seen_cids = set()
        with self.db.connection() as conn:
            for ch in chunks:
                if not ch.candidate_id or ch.candidate_id in seen_cids:
                    continue
                row = conn.execute(
                    "SELECT * FROM candidates WHERE candidate_id = ?;",
                    (ch.candidate_id,),
                ).fetchone()
                if row is None:
                    # Safely skip stale ChromaDB records not present in SQLite
                    continue
                seen_cids.add(ch.candidate_id)
                results.append(
                    self._row_to_summary(
                        row,
                        {
                            "evidence_snippet": ch.chunk_text[:250],
                            "relevance_score": round(ch.relevance_score, 4),
                            "page_number": ch.page_number,
                        },
                    )
                )
        return results

    def combined_search(
        self,
        name: Optional[str] = None,
        skills: Optional[List[str]] = None,
        experience: Optional[str] = None,
        min_score: Optional[float] = None,
        job_id: Optional[str] = None,
        filename: Optional[str] = None,
        semantic_query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        candidate_sets: List[Dict[str, Dict[str, Any]]] = []

        if name and name.strip():
            candidate_sets.append({r["candidate_id"]: r for r in self.search_by_name(name)})
        if skills:
            clean_skills = [s for s in skills if s and s.strip()]
            if clean_skills:
                candidate_sets.append({r["candidate_id"]: r for r in self.search_by_skills(clean_skills)})
        if experience and experience.strip():
            candidate_sets.append({r["candidate_id"]: r for r in self.search_by_experience(experience)})
        if min_score is not None:
            candidate_sets.append({r["candidate_id"]: r for r in self.search_by_score(min_score)})
        if job_id and job_id.strip():
            candidate_sets.append({r["candidate_id"]: r for r in self.search_by_job(job_id)})
        if filename and filename.strip():
            with self.db.connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM candidates WHERE LOWER(source_filename) LIKE LOWER(?);",
                    (f"%{filename.strip()}%",),
                ).fetchall()
            candidate_sets.append({r["candidate_id"]: self._row_to_summary(r) for r in rows})
        if semantic_query and semantic_query.strip():
            candidate_sets.append({r["candidate_id"]: r for r in self.semantic_search(semantic_query)})

        if not candidate_sets:
            with self.db.connection() as conn:
                rows = conn.execute("SELECT * FROM candidates ORDER BY created_at DESC LIMIT 50;").fetchall()
                return [self._row_to_summary(r) for r in rows]

        common_ids = set(candidate_sets[0].keys())
        for s in candidate_sets[1:]:
            common_ids &= set(s.keys())

        merged: List[Dict[str, Any]] = []
        for cid in common_ids:
            record = dict(candidate_sets[0][cid])
            for s in candidate_sets[1:]:
                record.update(s[cid])
            merged.append(record)
        return merged

