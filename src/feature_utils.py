import re
from datetime import datetime

# -------------------------------------------------
# TECHNICAL SKILL PATTERNS (GENERIC, NOT ROLE-BASED)
# -------------------------------------------------
TECH_PATTERNS = [
    r"machine learning",
    r"deep learning",
    r"feature engineering",
    r"data science",
    r"data pipelines?",
    r"model deployment",
    r"mlops",
    r"ab testing",
    r"monitoring",
    r"docker",
    r"kubernetes",
    r"sagemaker",
    r"jupyter notebooks?",
    r"python",
    r"scala",
    r"sql",
    r"tensorflow",
    r"pytorch",
    r"cloud",
    r"aws",
    r"azure",
    r"gcp",
    r"api",
    r"rest",
    r"linux"
]

import re

def detect_job_role(jd_text):
    """
    Extract clean job title from JD, removing prefixes like
    Job Title, Role, Position, etc.
    """
    lines = jd_text.lower().split("\n")

    for line in lines[:6]:
        # remove common prefixes
        line = re.sub(
            r"(job\s*title|role|position|we are hiring|hiring|opening)\s*[:\-]*",
            "",
            line
        )

        # keep only alphabetic job titles
        if any(word in line for word in ["engineer", "scientist", "developer", "manager", "analyst"]):
            clean_title = re.sub(r"[^a-z\s]", "", line)
            return clean_title.strip().upper()

    return "GENERAL"

# -------------------------------------------------
# CLEAN TEXT
# -------------------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text)

# -------------------------------------------------
# SKILL EXTRACTION FROM JD (FILTERED)
# -------------------------------------------------
def extract_jd_skills(jd_text):
    jd_text = clean_text(jd_text)

    skills = set()

    # 1️⃣ Extract multi-word technical patterns
    for pattern in TECH_PATTERNS:
        matches = re.findall(pattern, jd_text)
        for m in matches:
            skills.add(m.strip())

    # 2️⃣ Extract standalone tech keywords (safe list)
    single_skills = {
        "python","scala","sql","docker","kubernetes",
        "mlops","aws","azure","gcp","linux","api"
    }

    for s in single_skills:
        if s in jd_text:
            skills.add(s)

    return skills

# -------------------------------------------------
# SKILL MATCHING
# -------------------------------------------------
def match_resume_with_jd(resume_text, jd_skills):
    resume_text_clean = clean_text(resume_text)

    exact = []
    semantic = []
    missing = []

    for skill in jd_skills:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, resume_text_clean):
            exact.append(skill)
        elif semantic_skill_match(skill, resume_text):
            semantic.append(skill)
        else:
            missing.append(skill)

    total_covered = len(exact) + len(semantic)
    pct = round((total_covered / len(jd_skills)) * 100, 2) if jd_skills else 0

    return exact, semantic, missing, pct



import re
from datetime import datetime

# -------------------------------------------------
# EXPERIENCE SECTION ISOLATION
# -------------------------------------------------
def get_experience_section(text):
    """
    Extract only the EXPERIENCE section from resume text
    """
    text = text.lower()

    section_headers = [
        "experience",
        "work experience",
        "professional experience",
        "employment history"
    ]

    end_headers = [
        "education",
        "projects",
        "certifications",
        "skills",
        "summary",
        "objective",
        "publications",
        "achievements"
    ]

    start_idx = -1
    for h in section_headers:
        if h in text:
            start_idx = text.find(h)
            break

    if start_idx == -1:
        return ""

    sub_text = text[start_idx:]

    end_idx = len(sub_text)
    for h in end_headers:
        if h in sub_text:
            idx = sub_text.find(h)
            if idx > 0:
                end_idx = min(end_idx, idx)

    return sub_text[:end_idx]


# -------------------------------------------------
# EXPERIENCE EXTRACTION (ONLY FROM EXPERIENCE BLOCK)
# -------------------------------------------------
def extract_experience(text):
    """
    Returns experience in YEARS (month-accurate)
    ONLY from Experience section
    """
    exp_text = get_experience_section(text)

    if not exp_text:
        return 0.0

    # Date patterns like:
    # Jan 2022 – Mar 2023
    # January 2021 to Present
    pattern = re.findall(
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{4})"
        r"\s*(?:-|to|–)\s*"
        r"(present|current|"
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4})",
        exp_text
    )

    month_map = {
        "jan":1,"feb":2,"mar":3,"apr":4,"may":5,"jun":6,
        "jul":7,"aug":8,"sep":9,"oct":10,"nov":11,"dec":12
    }

    total_months = 0

    for match in pattern:
        start_month, start_year, end_part = match[0], int(match[1]), match[2]

        sm = month_map[start_month]

        if end_part in ["present", "current"]:
            now = datetime.today()
            ey, em = now.year, now.month
        else:
            em = month_map[end_part[:3]]
            ey = int(end_part[-4:])

        months = (ey - start_year) * 12 + (em - sm)

        # Safety check
        if 0 < months < 600:
            total_months += months

    return round(total_months / 12, 2)

def detect_job_seniority(job_title):
    """
    Detect seniority level from job title
    """
    title = job_title.lower()

    if any(k in title for k in ["senior", "lead", "principal", "staff", "architect"]):
        return "senior"
    elif any(k in title for k in ["mid", "ii", "level 2"]):
        return "mid"
    else:
        return "junior"


def extract_jd_yoe(jd_text):
    """
    Extract minimum years of experience required from JD
    """
    jd_text = jd_text.lower()

    patterns = [
        r"(\d+)\s*\+?\s*years",
        r"minimum\s*(\d+)\s*years",
        r"yoe\s*[>=>]\s*(\d+)"
    ]

    for p in patterns:
        m = re.search(p, jd_text)
        if m:
            return int(m.group(1))

    return 0

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize the semantic model once
_semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

# load once (safe)
def semantic_skill_match(skill, resume_text, threshold=0.45):
    """
    Check semantic coverage using sentence-level comparison
    """
    sentences = re.split(r"[.\n]", resume_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]

    skill_emb = _semantic_model.encode([skill])
    sent_embs = _semantic_model.encode(sentences)

    sims = cosine_similarity(skill_emb, sent_embs)[0]

    return max(sims) >= threshold

# -------------------------------------------------
# EDUCATION
# -------------------------------------------------
def extract_education(text):
    text = text.lower()
    keywords = [
        "bachelor","b.tech","btech","be",
        "computer science","data science",
        "master","m.tech","mba"
    ]
    return 1 if any(k in text for k in keywords) else 0
