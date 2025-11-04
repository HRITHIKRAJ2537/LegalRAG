import os
import pandas as pd
import PyPDF2
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# CHANGE THIS to your actual PDF folder
pdf_dir = r"archive/pdfs"
csv_path = r"judgments.csv"
output_tsv = r"indian_corpus_clerc.tsv"
batch_size = 500  # adjust as needed

# Global PDF index (filled in main)
all_pdfs = {}

def find_pdf(diary_no):
    """Find PDF by diary number prefix match"""
    for k, path in all_pdfs.items():
        if k.startswith(str(diary_no)):
            return path
    return None

def extract_text(pdf_path):
    """Extract text from a PDF safely"""
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            text = []
            for page in reader.pages:
                try:
                    t = page.extract_text()
                    if t:
                        text.append(t)
                except:
                    continue
            return " ".join(text)
    except:
        return ""

def extract_for_diary_no(dn):
    """Return tuple (diary_no, extracted_text)"""
    pdf_path = find_pdf(dn)
    if pdf_path and os.path.exists(pdf_path):
        return dn, extract_text(pdf_path)
    else:
        return dn, ""

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def main():
    global all_pdfs

    # Load diary numbers
    df = pd.read_csv(csv_path)
    diary_nos = df['diary_no'].astype(str).tolist()

    # Pre-index PDFs
    all_pdfs = {f.split('.')[0]: os.path.join(pdf_dir, f)
                for f in os.listdir(pdf_dir) if f.endswith(".pdf")}

    results = []
    for batch in chunks(diary_nos, batch_size):
        with Pool(processes=max(1, cpu_count() - 1)) as pool:
            batch_results = list(tqdm(pool.imap(extract_for_diary_no, batch), total=len(batch)))
            results.extend(batch_results)

    # Map results back
    text_dict = dict(results)
    df['full_text'] = df['diary_no'].astype(str).map(text_dict)

    # Save for CLERC
    clerc_input = df[['diary_no', 'full_text']].rename(columns={'diary_no': 'case_id', 'full_text': 'case_body'})
    clerc_input['citation'] = ""

    clerc_input.to_csv(output_tsv, sep="\t", header=False, index=False)
    print(f"Saved {len(clerc_input)} records with extracted text to {output_tsv}")

if __name__ == "__main__":   # <-- Required for Windows
    main()
