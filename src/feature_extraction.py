import pandas as pd
import re
from datetime import datetime

# ---------------------------
# Job-wise skill dictionary
# ---------------------------
JOB_SKILLS = {
    "ACCOUNTANT": ["accounting", "gst", "tax", "tally", "finance", "auditing", "excel", "balance sheet", "ledger", "taxation", "tds"],
    "ADVOCATE": ["legal", "court", "litigation", "contracts", "law", "case", "arbitration", "drafting", "legal research", "compliance"],
    "AGRICULTURE": ["farming", "agronomy", "crop management", "irrigation", "soil", "livestock", "pesticides", "harvesting", "agricultural science"],
    "APPAREL": ["fashion", "textile", "garment", "merchandising", "fabric", "pattern making", "apparel design", "styling", "tailoring"],
    "ARTS": ["fine arts", "creative", "illustration", "painting", "sculpture", "exhibition", "photography", "visual arts", "curation"],
    "AUTOMOBILE": ["automotive", "engine", "vehicle maintenance", "chassis", "mechanical engineering", "diagnostics", "auto parts", "cad"],
    "AVIATION": ["pilot", "flight operations", "aircraft maintenance", "aerospace", "cabin crew", "air traffic control", "ground handling", "safety"],
    "BANKING": ["retail banking", "loans", "mortgage", "credit analysis", "kyc", "investment", "risk management", "core banking", "customer service"],
    "BPO": ["customer support", "voice process", "non-voice", "call center", "inbound", "outbound", "crm", "telecalling", "service desk"],
    "BUSINESS-DEVELOPMENT": ["sales lead", "market research", "lead generation", "networking", "partnership", "strategy", "revenue growth", "b2b", "negotiation"],
    "CHEF": ["culinary", "cooking", "food safety", "menu planning", "pastry", "kitchen management", "catering", "cuisine", "plating"],
    "CONSTRUCTION": ["civil engineering", "site management", "architecture", "blueprint", "surveying", "safety standards", "project estimation", "concrete"],
    "CONSULTANT": ["strategy", "management consulting", "analysis", "problem solving", "business process", "advisory", "implementation", "stakeholder management"],
    "DESIGNER": ["graphic design", "ui/ux", "photoshop", "illustrator", "figma", "branding", "typography", "layout", "user research"],
    "DIGITAL-MEDIA": ["social media marketing", "seo", "sem", "content creation", "digital strategy", "copywriting", "analytics", "email marketing"],
    "ENGINEERING": ["mechanical", "electrical", "civil", "autocad", "solidworks", "project management", "technical specifications", "manufacturing"],
    "FINANCE": ["financial analysis", "wealth management", "stock market", "equity", "portfolio management", "budgeting", "sap", "investment banking"],
    "FITNESS": ["personal training", "gym", "nutrition", "yoga", "kinesiology", "physiotherapy", "wellness", "strength training", "rehabilitation"],
    "HEALTH CARE": ["nursing", "patient care", "medical", "diagnosis", "healthcare management", "pharmacology", "clinical", "hospital", "first aid"],
    "HR": ["recruitment", "payroll", "hr policies", "employee relations", "training", "onboarding", "performance management", "talent acquisition"],
    "INFORMATION TECHNOLOGY": ["software development", "cloud computing", "networking", "cybersecurity", "database", "python", "java", "it support", "linux", "aws"],
    "PUBLIC-RELATIONS": ["media relations", "press release", "communication", "crisis management", "branding", "publicity", "events", "journalism"],
    "SALES": ["direct sales", "retail sales", "closing", "crm", "target achievement", "merchandising", "cold calling", "sales strategy"],
    "TEACHER": ["pedagogy", "lesson planning", "classroom management", "curriculum", "special education", "tutoring", "student assessment", "e-learning"]
}

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12
}

# ---------------------------
# Skill extraction (Improved)
# ---------------------------
def extract_skills(clean_text, job_category):
    job_category = job_category.upper()
    required_skills = JOB_SKILLS.get(job_category, [])
    if not required_skills: return [], [], 0

    clean_text = clean_text.lower()
    found, missing = [], []

    for skill in required_skills:
        # Use partial matching for skills (e.g., 'tax' matches 'taxation')
        # But still use word boundaries to avoid 'art' matching 'part'
        pattern = r"\b" + re.escape(skill)
        if re.search(pattern, clean_text):
            found.append(skill)
        else:
            missing.append(skill)

    skill_match_pct = round((len(found) / len(required_skills)) * 100, 2)
    return found, missing, skill_match_pct

# ---------------------------
# Experience extraction
# ---------------------------
def get_experience_section(text):
    text = text.lower()
    start_keywords = ["experience", "work history", "professional background", "employment history"]
    end_keywords = ["education", "skills", "projects", "certifications", "summary"]

    start = -1
    for key in start_keywords:
        if key in text:
            start = text.find(key)
            break
    
    if start == -1: return ""
    sub_text = text[start:]
    end_positions = [sub_text.find(k) for k in end_keywords if sub_text.find(k) != -1 and sub_text.find(k) > 10]
    end = min(end_positions) if end_positions else len(sub_text)
    return sub_text[:end]

def extract_experience(text):
    if not text or len(text) < 5: return 0
    text = text.lower().replace('–', '-').replace('—', '-')
    total_months = 0
    today = datetime.today()

    # 1. Explicit mentions
    year_mentions = re.findall(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?|yr)", text)
    if year_mentions:
        return round(max(float(y) for y in year_mentions), 1)

    # 2. Date Ranges (Month Year)
    mon_regex = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s*(\d{4})"
    pattern = mon_regex + r"\s*(?:to|-|until)\s*(present|current|" + mon_regex + r")"

    for match in re.findall(pattern, text):
        sm, sy = match[0], int(match[1])
        if match[2] in ["present", "current"]:
            em, ey = today.month, today.year
        else:
            em, ey = match[3], int(match[4])
            em = MONTHS.get(em[:3], 1)
        total_months += (ey - sy) * 12 + (em - MONTHS.get(sm[:3], 1))

    # 3. Numeric Ranges (MM/YYYY)
    pattern_numeric = r"(\d{1,2})[/\-](\d{4})\s*(?:to|-)\s*(current|present|\d{1,2}[/\-]\d{4})"
    for sm, sy, end in re.findall(pattern_numeric, text):
        if end in ["current", "present"]:
            em, ey = today.month, today.year
        else:
            parts = re.split(r'[/\-]', end)
            em, ey = int(parts[0]), int(parts[1])
        total_months += (ey - int(sy)) * 12 + (int(sm) - em)

    # 4. Fallback Year-to-Year
    if total_months == 0:
        for sy, ey in re.findall(r"\b(19\d{2}|20\d{2})\s*(?:to|-)\s*(present|current|19\d{2}|20\d{2})\b", text):
            ey = today.year if ey in ["present", "current"] else int(ey)
            total_months += max(0, (ey - int(sy)) * 12)

    return round(total_months / 12, 1) if total_months > 0 else 0

# ---------------------------
# Education extraction
# ---------------------------
def extract_education(clean_text):
    clean_text = clean_text.lower()
    # Using \b word boundaries is critical so 'me' doesn't match 'management'
    patterns = [r"\bba\b", r"\bb\.a\b", r"\bbcom\b", r"\bb\.com\b", r"\bmba\b", r"\bbe\b", r"\bme\b", r"\bmca\b", r"\bb\.tech\b", r"\bm\.tech\b", "bachelor", "master", "phd"]
    for p in patterns:
        if re.search(p, clean_text): return 1
    return 0

# ---------------------------
# MAIN
# ---------------------------
def main():
    try:
        df = pd.read_csv("data/clean_resumes.csv")
    except FileNotFoundError:
        print("Error: clean_resumes.csv not found.")
        return

    features = []
    for _, row in df.iterrows():
        clean_text = str(row.get("clean_resume_text", ""))
        raw_text = str(row.get("resume_text", ""))
        category = str(row.get("job_category", ""))

        # SKILLS
        found, missing, skill_pct = extract_skills(clean_text, category)

        # EXPERIENCE (With Fallback)
        exp_text = get_experience_section(raw_text)
        experience = extract_experience(exp_text)
        if experience == 0: # If sectioning failed, scan whole text
            experience = extract_experience(raw_text)

        # EDUCATION
        education = extract_education(clean_text)

        features.append({
            "resume_file": row.get("resume_file", "unknown"),
            "job_category": category,
            "skill_match_pct": skill_pct,
            "found_skills": ", ".join(found),
            "missing_skills": ", ".join(missing),
            "experience_years": experience,
            "education_relevant": education
        })

    pd.DataFrame(features).to_csv("data/features.csv", index=False)
    print(f"✅ Processed {len(features)} resumes. features.csv created.")

if __name__ == "__main__":
    main()