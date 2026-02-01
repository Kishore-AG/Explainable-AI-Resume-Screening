from flask import Flask, render_template, request
import os
import re
import pdfplumber
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.feature_utils import (
    detect_job_role,
    detect_job_seniority,
    extract_jd_skills,
    match_resume_with_jd,
    extract_experience,
    extract_education,
    extract_jd_yoe
)

# -------------------------------------------------
# APP SETUP
# -------------------------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs("uploads", exist_ok=True)

model = joblib.load("models/resume_model.pkl")

# -------------------------------------------------
# LOAD BERT (ONCE)
# -------------------------------------------------
bert_model = SentenceTransformer("all-MiniLM-L6-v2")

def bert_similarity(resume_text, jd_text):
    embeddings = bert_model.encode([resume_text, jd_text])
    return float(
        cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    )

# -------------------------------------------------
# PDF TEXT EXTRACTION
# -------------------------------------------------
def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + " "
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# -------------------------------------------------
# HR-STYLE EXPLANATION
# -------------------------------------------------
def generate_hr_explanation(
    result,
    seniority,
    experience,
    required_yoe,
    bert_score,
    exact_skills,
    semantic_skills,
    missing_skills
):
    if result == "Fit":
        explanation = "The candidate is considered suitable for this role. "

        if seniority != "junior":
            explanation += (
                f"The role is classified as {seniority}-level, and the candidate "
                "meets the required experience threshold. "
            )

        if bert_score >= 0.6:
            explanation += (
                "Strong semantic alignment with the job responsibilities is observed. "
            )

        if missing_skills:
            explanation += (
                "Some advanced or tooling-specific skills are not explicitly listed, "
                "but the overall background indicates readiness to perform the role "
                "with minimal onboarding."
            )
    else:
        explanation = "The candidate does not fully meet the role requirements. "

        if experience < required_yoe:
            explanation += (
                f"The required experience level ({required_yoe}+ years) is not met. "
            )

        explanation += (
            "Additional role-specific experience or exposure is recommended."
        )

    return explanation

# -------------------------------------------------
# ROUTES
# -------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    resume = request.files["resume"]
    jd = request.form["job_description"]

    resume_path = os.path.join(app.config["UPLOAD_FOLDER"], resume.filename)
    resume.save(resume_path)

    # ---------------- TEXT EXTRACTION ----------------
    raw_text = extract_text_from_pdf(resume_path)
    clean_resume = clean_text(raw_text)

    # ---------------- JOB ROLE & SENIORITY ----------------
    role = detect_job_role(jd)
    seniority = detect_job_seniority(role)

    # ---------------- SKILL MATCHING ----------------
    jd_skills = extract_jd_skills(jd)
    exact, semantic, missing, skill_pct = match_resume_with_jd(
        raw_text, jd_skills
    )

    # ---------------- EXPERIENCE & EDUCATION ----------------
    experience = extract_experience(raw_text)
    education = extract_education(clean_resume)

    # ---------------- JD EXPERIENCE REQUIREMENT ----------------
    jd_min_yoe = extract_jd_yoe(jd)

    # ---------------- SENIORITY-BASED REQUIRED YOE ----------------
    if seniority == "senior":
        required_yoe = max(jd_min_yoe, 5)
    elif seniority == "mid":
        required_yoe = max(jd_min_yoe, 2)
    else:
        required_yoe = jd_min_yoe

    # ---------------- ML MODEL PROBABILITY ----------------
    X = [[skill_pct, experience, education]]
    ml_prob = float(model.predict_proba(X)[0][1])

    # ---------------- BERT SEMANTIC SCORE ----------------
    bert_score = bert_similarity(raw_text, jd)

    # ---------------- FINAL HYBRID SCORE ----------------
    final_score = float(0.6 * ml_prob + 0.4 * bert_score)

    # ---------------- FINAL HR-AWARE DECISION ----------------
    if experience < required_yoe:
        result = "Not Fit"
    elif seniority == "senior" and bert_score < 0.6:
        result = "Not Fit"
    elif bert_score >= 0.5:
        result = "Fit"
    else:
        result = "Fit" if final_score >= 0.45 else "Not Fit"

    # ---------------- HR EXPLANATION ----------------
    hr_explanation = generate_hr_explanation(
        result,
        seniority,
        experience,
        required_yoe,
        bert_score,
        exact,
        semantic,
        missing
    )

    return render_template(
        "result.html",
        result=result,
        role=role,
        seniority=seniority.capitalize(),
        skill_match=skill_pct,
        experience=experience,
        education=education,
        found_skills=", ".join(exact),
        semantic_skills=", ".join(semantic),
        missing_skills=", ".join(missing),
        ml_score=ml_prob,
        bert_score=bert_score,
        final_score=final_score,
        jd_min_yoe=jd_min_yoe,
        required_yoe=required_yoe,
        hr_explanation=hr_explanation
    )

# -------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
