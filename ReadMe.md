# Explainable Automated Resume Screening System (XAI)

This project implements an **Explainable AI-based Resume Screening System** that evaluates candidate resumes against job descriptions using a hybrid approach combining **rule-based features, machine learning, and transformer-based semantic analysis**.

## 🔍 Key Features
- Resume parsing from PDF documents
- Dynamic skill extraction from job descriptions
- Experience and education relevance analysis
- Hybrid scoring using:
  - Logistic Regression (structured features)
  - BERT semantic similarity (contextual understanding)
- Explainable AI outputs (HR-friendly explanations)
- Interactive web interface with:
  - Skill match visualization
  - Semantic coverage indicators
  - Dark/light mode and theme switching

## 🧠 Explainability (XAI)
The system provides transparent decision-making by:
- Showing matched, missing, and semantically covered skills
- Displaying individual feature contributions
- Generating recruiter-style explanations instead of black-box predictions

## 🛠 Tech Stack
- **Backend:** Python, Flask
- **ML:** Scikit-learn, Logistic Regression
- **NLP:** BERT (Sentence Transformers)
- **Frontend:** HTML, CSS, JavaScript
- **Visualization:** Dynamic skill bars, confidence indicators

## 📁 Project Structure
# Explainable Automated Resume Screening System (XAI)

This project implements an **Explainable AI-based Resume Screening System** that evaluates candidate resumes against job descriptions using a hybrid approach combining **rule-based features, machine learning, and transformer-based semantic analysis**.

## 🔍 Key Features
- Resume parsing from PDF documents
- Dynamic skill extraction from job descriptions
- Experience and education relevance analysis
- Hybrid scoring using:
  - Logistic Regression (structured features)
  - BERT semantic similarity (contextual understanding)
- Explainable AI outputs (HR-friendly explanations)
- Interactive web interface with:
  - Skill match visualization
  - Semantic coverage indicators
  - Dark/light mode and theme switching

## 🧠 Explainability (XAI)
The system provides transparent decision-making by:
- Showing matched, missing, and semantically covered skills
- Displaying individual feature contributions
- Generating recruiter-style explanations instead of black-box predictions

## 🛠 Tech Stack
- **Backend:** Python, Flask
- **ML:** Scikit-learn, Logistic Regression
- **NLP:** BERT (Sentence Transformers)
- **Frontend:** HTML, CSS, JavaScript

## 📁 Project Structure
XAI_Resume_proj/
├── app.py
├── src/
│ ├── feature_extraction.py
│ └── bert_utils.py
├── templates/
│ ├── index.html
│ └── result.html
├── static/
│ └── style.css
├── models/
│ └── resume_model.pkl
└── README.md