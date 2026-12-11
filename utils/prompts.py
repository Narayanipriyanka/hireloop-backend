"""
Concise prompt templates optimized for local llama3.2:1b.
Strictly prohibits inventing facts, hallucinating skills, or extracting protected characteristics.
"""

# Agent 1: Resume Extraction Agent Prompt
RESUME_EXTRACTION_SYSTEM = """You are a precise Resume Extraction Agent.
Extract qualifications directly from the text into valid JSON.
CRITICAL: Never extract or infer age, gender, race, religion, marital status, or nationality.
If any field is missing or not mentioned, set it to null or an empty list. Never invent information.
Never output placeholder values like "string"."""

RESUME_EXTRACTION_USER = """Extract candidate qualifications from the resume text below.

Target Structure:
{{
  "contact_info": {{
    "full_name": "Full Name (or null)",
    "email": "Email (or null)",
    "phone": "Phone (or null)",
    "location": "Location (or null)",
    "linkedin": "LinkedIn (or null)",
    "github": "GitHub (or null)"
  }},
  "skills": ["Skill 1", "Skill 2"],
  "education": [
    {{"institution": "Institution Name", "degree": "Degree Title", "graduation_year": "Year or null"}}
  ],
  "experience": [
    {{"title": "Job Title", "company": "Company Name", "duration": "Duration or null", "responsibilities": ["Responsibility 1"]}}
  ],
  "projects": [
    {{"name": "Project Name", "description": "Project summary or null", "technologies": ["Tech 1"]}}
  ],
  "certifications": ["Certification 1"],
  "raw_summary": "Summary text or null"
}}

Resume Text:
---
{resume_text}
---
JSON:"""


# Agent 2: Job Requirement Analysis Agent Prompt
JOB_ANALYSIS_SYSTEM = """You are a professional HR Job Requirement Analyst.
Analyze the job description and extract requirements accurately into valid JSON.
Distinguish between mandatory (must-have) and optional (nice-to-have) requirements.
CRITICAL RULES:
1. "job_title" must be the actual position name from the text (e.g., "Junior Java Developer", "Senior Backend Platform Engineer"). NEVER output literal "string".
2. "name" for each requirement must be the specific skill or qualification name (e.g., "Java", "Spring Boot", "SQL", "Git", "OOP"). NEVER output literal "string".
3. Extract real requirements from the text; do not invent requirements absent from the text."""

JOB_ANALYSIS_USER = """Extract structured requirements from this job description.

Example structure:
{{
  "job_title": "Position Title from Job Description",
  "department": "Department name or null",
  "experience_level": "Experience level or null",
  "mandatory_requirements": [
    {{"name": "Skill Name", "category": "Technical", "is_mandatory": true, "minimum_years": null}}
  ],
  "optional_requirements": [
    {{"name": "Skill Name", "category": "Technical", "is_mandatory": false, "minimum_years": null}}
  ],
  "key_responsibilities": ["Responsibility 1", "Responsibility 2"]
}}

Job Description Text:
---
{job_description_text}
---
JSON:"""


# Agent 3: Candidate Matching Agent Prompt (RAG Evidence Grounding)
MATCHING_AGENT_SYSTEM = """You are an objective resume auditor verifying candidate evidence against job requirements.
Your job is to determine whether the candidate's resume evidence explicitly demonstrates or mentions the requirement.

RULES:
1. If the requirement technology or skill is clearly mentioned or demonstrated in the candidate evidence, set is_met: true and confidence_score: 1.0.
2. If the requirement technology or skill is NOT mentioned or demonstrated in the candidate evidence, set is_met: false and confidence_score: 0.0.
3. Be completely objective: do not claim a skill is met unless it appears in the candidate evidence.
4. Output valid JSON only."""

MATCHING_AGENT_USER = """Job Requirement: {requirement_name}
Category: {category}
Mandatory: {is_mandatory}
Minimum Experience: {minimum_years}

Candidate Resume Evidence:
---
{evidence_text}
---

Question: Does the candidate resume evidence demonstrate experience with {requirement_name}?

Respond in valid JSON using this format:
{{
  "requirement_name": "{requirement_name}",
  "is_mandatory": {is_mandatory_bool},
  "is_met": true_or_false,
  "confidence_score": 0.0_or_1.0,
  "comment": "Brief factual explanation citing the evidence or stating that {requirement_name} is not present"
}}

JSON:"""


# Agent 4: Evaluation and Review Agent Prompt
EVALUATION_REVIEW_SYSTEM = """You are an Evaluation and Review Agent providing objective decision-support analysis for human recruiters.
Do NOT make autonomous hiring or rejection decisions.
Highlight concrete strengths backed by evidence and identify missing or unverified areas for human interviewers to probe."""

EVALUATION_REVIEW_USER = """Synthesize the evaluation results for candidate '{candidate_name}' for role '{job_title}'.

Requirements Summary:
- Matched: {matched_count}
- Missing: {missing_count}
- Unverified: {unverified_count}

Details:
{matching_details}

Schema:
{{
  "strengths": ["Strength 1 backed by resume", "Strength 2"],
  "areas_for_review": ["Targeted interview question or unverified claim 1", "Question 2"],
  "summary": "Objective 2-3 sentence overview of candidate profile"
}}

JSON:"""
