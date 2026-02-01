import pdfplumber
import os

import pdfplumber
import os

def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}", flush=True)

    return text.strip()



def extract_all_resumes_recursive(root_folder):
    data = []
    count = 0

    print("🔍 Scanning all resume folders...\n", flush=True)

    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if file.lower().endswith(".pdf"):
                count += 1

                pdf_path = os.path.join(root, file)
                job_category = os.path.basename(root)

                print(f"[{count}] Reading {job_category}/{file}", flush=True)

                resume_text = extract_text_from_pdf(pdf_path)

                data.append({
                    "resume_file": file,
                    "job_category": job_category,
                    "resume_text": resume_text
                })

    print(f"\n✅ Total PDFs processed: {count}", flush=True)
    return data
