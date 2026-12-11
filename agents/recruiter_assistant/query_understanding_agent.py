"""
Agent 1: QueryUnderstandingAgent
Converts natural-language recruiter questions into a structured QueryPlan.
Uses fast deterministic rules first to minimize CPU LLM calls, falling back
to LLMService.generate_structured only when needed.
"""
import difflib
import re
from typing import Dict, List, Optional

from schemas.assistant_schema import (
    AssistantIntent,
    ConversationContext,
    QueryPlan,
)
from services.llm_service import LLMService


class QueryUnderstandingAgent:
    KNOWN_SKILLS = [
        "python", "django", "fastapi", "flask", "java", "spring boot", "spring",
        "postgresql", "postgres", "sql", "mysql", "react", "node.js", "nodejs",
        "aws", "docker", "kubernetes", "microservices", "git", "chromadb", "rag",
    ]

    IMPERATIVE_VERBS = {
        "give", "show", "find", "get", "tell", "list", "fetch",
        "retrieve", "compare", "identify", "check", "display", "provide",
        "summarize", "explain", "check",
    }

    NON_NAME_WORDS = {
        "me", "us", "the", "a", "an", "and", "or", "of", "for", "with", "about",
        "on", "in", "to", "from", "by", "who", "whose", "what", "which", "why",
        "how", "did", "does", "do", "is", "are", "was", "were", "have", "has",
        "had", "he", "she", "him", "his", "her", "they", "their", "it", "its", "this", "that", "these", "those",
        "candidate", "candidates", "person", "people", "profile", "profiles",
        "phone", "mobile", "number", "numbers", "numer", "email", "emails",
        "address", "addresses", "adress", "residential", "contact", "details", "info",
        "education", "qualification", "qualifications", "qualifictaion", "highest", "degree", "percentage", "percent", "cgpa", "gpa", "marks", "scored",
        "information", "project", "projects", "skill", "skills", "experience",
        "experiences", "technologies", "technology", "score", "scores",
        "screening", "history", "results", "result", "run", "runs", "job",
        "jobs", "backend", "frontend", "developer", "engineer", "junior",
        "senior", "complete", "only", "all", "latest", "last", "previous",
        "past", "completed", "worked", "receive", "mandatory", "requirements",
        "spring", "boot", "java", "python", "django", "fastapi", "flask",
        "postgresql", "postgres", "sql", "mysql", "react", "node", "nodejs",
        "aws", "docker", "kubernetes", "microservices", "git", "chromadb", "rag",
        "please", "pls", "plz", "can", "you", "could", "would", "want", "need",
        "them", "both", "just", "also", "too", "send", "share", "give",
    }

    _ABBREV_MAP: Dict[str, str] = {
        "ph": "phone",
        "phn": "phone",
        "mob": "mobile",
        "num": "number",
        "no": "number",
        "nos": "numbers",
        "addr": "address",
        "exp": "experience",
        "proj": "projects",
        "projs": "projects",
        "tech": "technologies",
        "pls": "please",
        "plz": "please",
        "info": "information",
        "cand": "candidate",
        "cands": "candidates",
        "gve": "give",
        "shw": "show",
        "fnd": "find",
        "gt": "get",
    }

    _CANONICAL_TERMS = sorted(
        {
            "phone", "mobile", "number", "numbers", "email", "emails", "address",
            "addresses", "contact", "details", "profile", "profiles", "project",
            "projects", "skill", "skills", "experience", "experiences",
            "technologies", "technology", "summarize", "summary", "compare",
            "comparison", "candidate", "candidates", "screening", "history",
            "score", "scores", "explain", "analytics", "statistics",
            "distribution", "mandatory", "requirements", "qualified",
            "python", "django", "fastapi", "flask", "java", "spring",
            "postgresql", "postgres", "mysql", "react", "nodejs", "docker",
            "kubernetes", "microservices", "chromadb", "give", "show", "find",
            "fetch", "retrieve", "display", "provide", "tell", "list",
        }
    )

    def __init__(self, llm_service: Optional[LLMService] = None):
        self.llm = llm_service

    @classmethod
    def _normalize_query_typos(cls, text: str) -> str:
        """
        Deterministically normalize common HR abbreviations and spelling typos
        in lowercase query text without corrupting candidate names.
        """
        if not text:
            return ""
        tokens = re.findall(r"[a-zA-Z0-9_]+|[^a-zA-Z0-9_\s]+|\s+", text)
        out: List[str] = []
        for tok in tokens:
            if not tok.isalpha():
                out.append(tok)
                continue
            low = tok.lower()
            if low in cls._ABBREV_MAP:
                out.append(cls._ABBREV_MAP[low])
                continue
            if low in cls._CANONICAL_TERMS or low in cls.NON_NAME_WORDS or low in cls.IMPERATIVE_VERBS:
                out.append(tok)
                continue
            if len(low) >= 4:
                matches = difflib.get_close_matches(low, cls._CANONICAL_TERMS, n=1, cutoff=0.80)
                if matches:
                    out.append(matches[0])
                    continue
            out.append(tok)
        return "".join(out)

    @classmethod
    def _extract_candidate_names(cls, text: str) -> List[str]:
        """
        Extract candidate names cleanly without absorbing leading imperative verbs
        or trailing field/stop words, supporting both capitalized and lowercase names
        (e.g. 'give arjun rao and meera sharma phone numbers' -> ['Arjun Rao', 'Meera Sharma']).
        """
        cleaned = re.sub(r"['’]s\b", "", text or "")
        # Strip leading imperative verb + optional 'me'/'us'
        cleaned = re.sub(
            r"^\s*(?:" + "|".join(sorted(cls.IMPERATIVE_VERBS)) + r")\b(?:\s+(?:me|us)\b)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        stop_all = cls.IMPERATIVE_VERBS | cls.NON_NAME_WORDS
        names: List[str] = []

        # 1. Try capitalized phrases first (preserves exact casing for multi-word names)
        raw_candidates = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b", cleaned)
        for phrase in raw_candidates:
            tokens = phrase.split()
            while tokens and tokens[0].lower() in stop_all:
                tokens.pop(0)
            while tokens and tokens[-1].lower() in stop_all:
                tokens.pop()
            if not tokens:
                continue
            name = " ".join(tokens)
            if name not in names:
                names.append(name)

        if names:
            return names

        # 2. Fallback for lowercase / mixed-case queries: split on conjunctions/delimiters
        segments = re.split(r"\s*(?:,|&|\band\b|\bvs\b|\bversus\b)\s*", cleaned, flags=re.IGNORECASE)
        for seg in segments:
            words = re.findall(r"[A-Za-z]+", seg)
            while words and words[0].lower() in stop_all:
                words.pop(0)
            while words and words[-1].lower() in stop_all:
                words.pop()
            # Filter out any remaining stop/non-name words inside the segment
            filtered = [w for w in words if w.lower() not in stop_all]
            if 1 <= len(filtered) <= 3:
                name = " ".join(w.capitalize() for w in filtered)
                if name not in names:
                    names.append(name)
        return names

    @staticmethod
    def _extract_requested_fields(q_lower: str) -> List[str]:
        req_fields: List[str] = []
        if "phone" in q_lower or "mobile" in q_lower:
            req_fields.append("phone")
        if "email" in q_lower:
            req_fields.append("email")
        if "address" in q_lower:
            req_fields.append("address")
        if any(w in q_lower for w in ("education", "qualification", "qualifictaion", "degree", "percentage", "percent", "cgpa", "gpa", "marks")):
            req_fields.append("education")
        if "project" in q_lower or "worked on" in q_lower:
            req_fields.append("projects")
        if "technologies" in q_lower or "skills" in q_lower:
            req_fields.append("skills")
        if "experience" in q_lower:
            req_fields.append("experience")
        if not req_fields or "complete" in q_lower or "tell me about" in q_lower or "summarize" in q_lower:
            req_fields = ["all"]
        return req_fields

    @classmethod
    def _extract_requested_projects(cls, text: str, q_lower: str) -> List[str]:
        if not any(k in q_lower for k in ("project", "projects", "worked on")):
            return []
        projects: List[str] = []
        for skill in cls.KNOWN_SKILLS:
            if re.search(rf"\b{re.escape(skill)}\b", q_lower):
                # Preserve clean display casing for known multi-word/acronym terms
                label = {
                    "spring boot": "Spring Boot",
                    "aws": "AWS",
                    "sql": "SQL",
                    "rag": "RAG",
                    "postgresql": "PostgreSQL",
                    "nodejs": "Node.js",
                    "node.js": "Node.js",
                    "chromadb": "ChromaDB",
                    "fastapi": "FastAPI",
                }.get(skill, skill.title())
                if label not in projects:
                    projects.append(label)
        return projects

    def understand(
        self,
        question: str,
        context: Optional[ConversationContext] = None,
    ) -> QueryPlan:
        clean = (question or "").strip()
        if not clean:
            return QueryPlan(
                intent=AssistantIntent.CLARIFICATION_NEEDED,
                raw_question=clean,
                is_ambiguous=True,
                clarification_prompt="Please enter a recruitment question (e.g., 'Find Python developers' or 'Show recruitment summary').",
            )

        normalized_clean = self._normalize_query_typos(clean)
        q_lower = normalized_clean.lower()
        ctx = context or ConversationContext()

        # 1. Deterministic follow-up reference resolution (e.g. "compare the first two")
        if "compare" in q_lower and ("first two" in q_lower or "top two" in q_lower):
            if len(ctx.last_candidate_ids) < 2:
                return QueryPlan(
                    intent=AssistantIntent.CLARIFICATION_NEEDED,
                    raw_question=clean,
                    is_ambiguous=True,
                    clarification_prompt="I need at least two candidates from a previous result to compare. Which candidates would you like to compare?",
                )
            return QueryPlan(
                intent=AssistantIntent.COMPARE_CANDIDATES,
                raw_question=clean,
                candidate_ids=ctx.last_candidate_ids[:2],
                job_id=ctx.last_job_id,
                reference_indices=[0, 1],
            )

        # 2. Ambiguous singular / pronoun reference ("this candidate", "he", "his", "him", "she", "her")
        has_pronoun = bool(re.search(r"\b(he|him|his|she|her|this candidate|that candidate|the candidate|previous candidate)\b", q_lower))
        if has_pronoun and not re.findall(r"\b([A-Z][a-z]+)\b", re.sub(r"^(Tell|Show|What|Give|How|Compare|Why)\b", "", clean)):
            if len(ctx.last_candidate_ids) > 1:
                return QueryPlan(
                    intent=AssistantIntent.CLARIFICATION_NEEDED,
                    raw_question=clean,
                    is_ambiguous=True,
                    clarification_prompt=(
                        f"Multiple candidates ({len(ctx.last_candidate_ids)}) were in the previous result. "
                        "Please specify which candidate you mean by name or candidate ID."
                    ),
                )
            if len(ctx.last_candidate_ids) == 0:
                return QueryPlan(
                    intent=AssistantIntent.CLARIFICATION_NEEDED,
                    raw_question=clean,
                    is_ambiguous=True,
                    clarification_prompt="Which candidate are you referring to? Please provide their name or candidate ID.",
                )

        # 3. Deterministic intent & filter extraction
        skills = [s for s in self.KNOWN_SKILLS if re.search(rf"\b{re.escape(s)}\b", q_lower)]
        score_match = re.search(r"(?:above|over|>=|>|at least)\s*(\d{1,3})\s*%?", q_lower)
        exact_score_match = re.search(r"(\d{1,3})\s*%", q_lower)
        top_n_match = re.search(r"top\s+(\d+|five|three|two)", q_lower)
        top_n_map = {"two": 2, "three": 3, "five": 5}
        top_n = None
        if top_n_match:
            val = top_n_match.group(1)
            top_n = top_n_map.get(val, int(val) if val.isdigit() else None)

        min_score = float(score_match.group(1)) if score_match else None

        if any(w in q_lower for w in ["summary", "analytics", "how many", "statistics", "distribution", "which jobs have"]):
            return QueryPlan(intent=AssistantIntent.ANALYTICS, raw_question=clean)

        _early_fields = self._extract_requested_fields(q_lower)
        if any(f in _early_fields for f in ("education", "address", "phone", "email")):
            _early_names = self._extract_candidate_names(normalized_clean)
            if _early_names:
                return QueryPlan(
                    intent=AssistantIntent.CANDIDATE_PROFILE if len(_early_names) == 1 else AssistantIntent.CONTACT_LOOKUP,
                    candidate_names=_early_names,
                    requested_fields=_early_fields,
                    raw_question=clean,
                )

        if "compare" in q_lower:
            names = self._extract_candidate_names(normalized_clean)
            req_projects = self._extract_requested_projects(clean, q_lower)
            criteria: List[str] = []
            if "project" in q_lower:
                criteria.append("projects")
            if "skill" in q_lower:
                criteria.append("skills")
            if "experience" in q_lower:
                criteria.append("experience")
            if "score" in q_lower:
                criteria.append("score")
            return QueryPlan(
                intent=AssistantIntent.COMPARE_CANDIDATES,
                raw_question=clean,
                candidate_names=names,
                job_id=ctx.last_job_id,
                requested_projects=req_projects,
                comparison_criteria=criteria,
                expected_result_count=len(names) if names else None,
                entity_types={n: "candidate" for n in names},
            )

        # Global or job-specific screening history vs candidate-specific screening history
        is_history_query = (
            any(
                w in q_lower
                for w in [
                    "screening history",
                    "screening details",
                    "screening information",
                    "screening results",
                    "screening runs",
                    "latest screening",
                    "previous screening",
                    "past screening",
                    "last screening",
                    "what happened in",
                    "screened for",
                    "were screened",
                    "jobs have been screened",
                    "history of",
                ]
            )
            and "score" not in q_lower
        ) or ("its details" in q_lower and ctx.last_job_id is not None)
        if is_history_query:
            cleaned_q = re.sub(r"'s\b", "", clean)
            stop_hist = {
                "show", "display", "get", "view", "list", "give", "me", "what", "is", "the",
                "previous", "past", "latest", "last", "completed", "screening", "history",
                "details", "information", "runs", "run", "results", "result", "of", "for",
                "in", "jobs", "have", "been", "screened", "were", "which", "candidates",
                "happened", "his", "her", "its", "this", "candidate", "all",
                "junior", "java", "developer", "backend", "frontend", "engineer",
            }
            cand_names = [
                n for n in re.findall(r"\b([A-Z][a-z]+)\b", cleaned_q)
                if n.lower() not in stop_hist
            ]
            if not cand_names:
                poss = re.findall(r"\b([a-zA-Z]+)'s\b", clean)
                cand_names = [m for m in poss if m.lower() not in stop_hist]

            has_cand_pronoun = bool(re.search(r"\b(his|her|this candidate|that candidate)\b", q_lower))
            if cand_names or (has_cand_pronoun and len(ctx.last_candidate_ids) == 1):
                return QueryPlan(
                    intent=AssistantIntent.SCREENING_HISTORY,
                    raw_question=clean,
                    candidate_ids=ctx.last_candidate_ids[:1] if (not cand_names and len(ctx.last_candidate_ids) == 1) else [],
                    candidate_names=cand_names,
                )
            return QueryPlan(
                intent=AssistantIntent.JOB_QUERY,
                raw_question=clean,
                job_id=ctx.last_job_id,
            )

        if any(w in q_lower for w in ["why", "explain", "receive", "mandatory requirements", "screening score", "last screening"]):
            cids = ctx.last_candidate_ids[:1] if len(ctx.last_candidate_ids) == 1 else []
            cleaned_q = re.sub(r"'s\b", "", clean)
            names = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", cleaned_q)
            stop = {"why", "did", "what", "was", "show", "his", "her", "last", "previous", "screening", "score", "results", "result", "receive"}
            names = [n for n in names if n.lower() not in stop]
            return QueryPlan(
                intent=AssistantIntent.EXPLAIN_SCORE,
                raw_question=clean,
                candidate_ids=cids if not names else [],
                candidate_names=names,
                min_score=float(exact_score_match.group(1)) if exact_score_match else None,
            )

        if any(w in q_lower for w in ["summarize", "profile", "technical skills and experience", "email", "phone", "mobile", "address", "projects", "project", "worked on", "technologies", "tell me about", "experience does"]):
            names = self._extract_candidate_names(normalized_clean)
            cids = ctx.last_candidate_ids[:1] if (not names and len(ctx.last_candidate_ids) == 1) else []
            req_fields = self._extract_requested_fields(q_lower)
            req_projects = self._extract_requested_projects(clean, q_lower)
            # If query has no candidate names and asks to "find candidates who worked on ...", treat as SEARCH_CANDIDATES
            if not names and not cids and skills and any(w in q_lower for w in ["find", "search", "who worked on", "candidates"]):
                return QueryPlan(
                    intent=AssistantIntent.SEARCH_CANDIDATES,
                    raw_question=clean,
                    skills=skills,
                    min_score=min_score,
                    top_n=top_n,
                    requested_projects=req_projects,
                )

            return QueryPlan(
                intent=AssistantIntent.CANDIDATE_PROFILE,
                raw_question=clean,
                candidate_ids=cids,
                candidate_names=names,
                requested_fields=req_fields,
                requested_attributes=list(req_fields),
                requested_projects=req_projects,
                expected_result_count=len(names) if names else (len(cids) if cids else None),
                entity_types={n: "candidate" for n in names},
                retrieval_tasks=[{"candidate": n, "fields": req_fields} for n in names],
            )

        if any(w in q_lower for w in ["top ", "job", "jobs", "qualified candidates"]):
            return QueryPlan(
                intent=AssistantIntent.JOB_QUERY if "job" in q_lower and not skills else AssistantIntent.SEARCH_CANDIDATES,
                raw_question=clean,
                skills=skills,
                min_score=min_score,
                top_n=top_n,
            )

        if skills or min_score is not None or any(w in q_lower for w in ["find", "show", "search", "candidates"]):
            return QueryPlan(
                intent=AssistantIntent.SEARCH_CANDIDATES,
                raw_question=clean,
                skills=skills,
                min_score=min_score,
                top_n=top_n,
                semantic_query=clean if not skills and min_score is None else None,
            )

        # 4. Optional LLM fallback for complex/unrecognized queries
        if self.llm is not None:
            try:
                plan = self.llm.generate_structured(
                    prompt=f"Convert this recruiter question into a QueryPlan JSON: {clean}",
                    response_model=QueryPlan,
                    system_instruction="Extract intent and filters. Never invent candidate IDs or scores.",
                )
                plan.raw_question = clean
                plan.used_llm = True
                return plan
            except Exception:
                pass

        return QueryPlan(
            intent=AssistantIntent.SEARCH_CANDIDATES,
            raw_question=clean,
            semantic_query=clean,
        )

