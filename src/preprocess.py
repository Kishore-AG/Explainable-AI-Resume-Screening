import pandas as pd
import re
import os
from extract_text import extract_all_resumes_recursive

RESUME_FOLDER = "data/resumes/"

print("Resume folder exists:", os.path.exists(RESUME_FOLDER), flush=True)

resume_data = extract_all_resumes_recursive(RESUME_FOLDER)

df = pd.DataFrame(resume_data)

print("Columns:", df.columns, flush=True)
print("Total rows:", len(df), flush=True)

# remove empty text
df = df[df["resume_text"].astype(str).str.strip() != ""]

df["resume_text"] = df["resume_text"]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'\+?\d[\d -]{8,}\d', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df["clean_resume_text"] = df["resume_text"].apply(clean_text)

df.to_csv("data/clean_resumes.csv", index=False)

print("\n🎉 ALL resumes processed and saved to clean_resumes.csv", flush=True)
