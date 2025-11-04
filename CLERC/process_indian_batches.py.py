import os
import pandas as pd
import json
import pdfplumber
import re

# Configuration
METADATA_FILE = r"Indian/archive/judgments.csv"
PDF_BASE_DIR = r"Indian/archive/pdfs"
OUTPUT_DIR = r"Indian/archive/processed_batches"
BATCH_SIZE = 1000
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_next_batch_number():
    existing_batches = []
    for fname in os.listdir(OUTPUT_DIR):
        if fname.startswith("rich_batch_") and fname.endswith(".jsonl"):
            num_str = fname.replace("rich_batch_", "").replace(".jsonl", "")
            try:
                existing_batches.append(int(num_str))
            except: pass
    return (max(existing_batches) + 1) if existing_batches else 1

def generate_id(row):
    diary = str(row.get("diary_no", "")).strip()
    case_no = str(row.get("case_no", "")).strip().replace(" ", "").replace("/", "-")
    if diary and case_no:
        return f"{diary}_{case_no}"
    return diary or case_no or "unknown_id"

def match_pdf_file(row, pdf_index):
    temp_link = str(row.get("temp_link", "")).strip()
    if temp_link:
        base = os.path.basename(temp_link)
        possible = base.replace(".pdf", "").lower()
        for fname, fpath in pdf_index.items():
            if possible in fname.lower():
                return fpath
    diary = str(row.get("diary_no", "")).strip()
    if diary:
        for fname, fpath in pdf_index.items():
            if diary in fname:
                return fpath
    return None

def extract_text_from_pdf(pdf_path):
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
            return "\n".join(pages).strip()
    except:
        return None

def index_pdf_files(base_dir):
    pdf_index = {}
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_index[file] = os.path.join(root, file)
    return pdf_index



def parse_metadata_from_text(text):
    fields = {}

    # Normalize line breaks
    norm_text = text.replace('\r\n', '\n').replace('\r', '\n')

    # Extract PETITIONER: (handles multiple lines until next label)
    petitioner_match = re.search(r'PETITIONER:\s*(.*?)\n(?=[A-Z ]+?:)', norm_text + '\n', re.S | re.I)
    fields["petitioner"] = petitioner_match.group(1).strip() if petitioner_match else ""

    # Extract RESPONDENT:
    respondent_match = re.search(r'RESPONDENT:\s*(.*?)\n(?=[A-Z ]+?:)', norm_text + '\n', re.S | re.I)
    fields["respondent"] = respondent_match.group(1).strip() if respondent_match else ""

    # Extract DATE OF JUDGMENT: (capture date-like substring)
    date_match = re.search(r'DATE OF JUDGMENT:?\s*([\d/]+)', norm_text, re.I)
    fields["date_of_judgment"] = date_match.group(1).strip() if date_match else ""

    # Extract BENCH: can be multi-line until next label or blank line
    bench_match = re.search(r'BENCH:\s*(.*?)(?:\n[A-Z ]{2,}?:|\n\n)', norm_text + '\n\n', re.S | re.I)
    if bench_match:
        bench_text = bench_match.group(1).strip()
        # Remove header repetition if present
        bench_text = re.sub(r"(?:BENCH:\s*)+", "", bench_text, flags=re.I).strip()
        fields["bench"] = " ".join(bench_text.split())
    else:
        fields["bench"] = ""

    # Extract ACT:
    act_match = re.search(r'ACT:\s*(.*?)(?:\n[A-Z ]{2,}?:|\n\n)', norm_text + '\n\n', re.S | re.I)
    fields["act"] = act_match.group(1).strip() if act_match else ""

    # Extract HEADNOTE:
    headnote_match = re.search(r'HEADNOTE:\s*(.*?)(?:\n[A-Z ]{2,}?:|\n\n)', norm_text + '\n\n', re.S | re.I)
    fields["headnote"] = headnote_match.group(1).strip() if headnote_match else ""

    # Extract CITATIONS from lines starting with CITATION or via regex matching common citation formats
    # First try label 'CITATION:'
    citation_label_match = re.search(r'CITATION:\s*(.*?)(?:\n[A-Z ]{2,}?:|\n\n)', norm_text + '\n\n', re.S | re.I)
    if citation_label_match:
        citations_raw = citation_label_match.group(1).strip()
        # Split multiple citations by typical separators
        citations = re.split(r'\s{2,}|[,;]\s*', citations_raw)
        citations = [c.strip() for c in citations if c.strip()]
        fields["citations"] = citations
    else:
        # fallback heuristic regex for case citations (e.g. "1973 AIR 602", "1973 SCC (1) 310", or "M.S. Sheriff v. State of Madras")
        citations = re.findall(r'(\d{4} [A-Z]{2,} \d+|\b[A-Z][a-zA-Z.]* v\. [A-Z][a-zA-Z.]*\b)', norm_text)
        fields["citations"] = citations

    # Capture entire judgment text after "HEADNOTE" or after "JUDGMENT:" label
    judgment_match = re.search(r'(?:JUDGMENT:|ORDER:)(.*)', norm_text, re.S | re.I)
    if judgment_match:
        fields["judgment"] = judgment_match.group(1).strip()
    else:
        # fallback: from after HEADNOTE if present
        headnote_pos = norm_text.lower().find('headnote:')
        if headnote_pos != -1:
            fields["judgment"] = norm_text[headnote_pos + 9:].strip()
        else:
            # else full text as judgment fallback
            fields["judgment"] = norm_text.strip()

    return fields

def main():
    df = pd.read_csv(METADATA_FILE)
    pdf_index = index_pdf_files(PDF_BASE_DIR)
    batch_num = get_next_batch_number()

    start_idx = (batch_num - 1) * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, len(df))

    if start_idx >= len(df):
        print("✅ All rows have been processed. No more batches left.")
        return

    batch_df = df.iloc[start_idx:end_idx]
    print(f"✅ Processing batch {batch_num} — rows {start_idx} to {end_idx-1}")

    rich_out = os.path.join(OUTPUT_DIR, f"rich_batch_{batch_num}.jsonl")
    matches_out = os.path.join(OUTPUT_DIR, f"matches_batch_{batch_num}.csv")
    missing_out = os.path.join(OUTPUT_DIR, f"missing_batch_{batch_num}.csv")

    matched_rows = []
    missing_rows = []

    with open(rich_out, "w", encoding="utf-8") as jsonl_file:
        for _, row in batch_df.iterrows():
            pdf_path = match_pdf_file(row, pdf_index)
            if pdf_path:
                text = extract_text_from_pdf(pdf_path)
                if text:
                    unique_id = generate_id(row)
                    meta = parse_metadata_from_text(text)
                    case_obj = {
                        "id": unique_id,
                        "petitioner": meta["petitioner"] or row.get("petitioner", ""),
                        "respondent": meta["respondent"] or row.get("respondent", ""),
                        "date_of_judgment": meta["date_of_judgment"] or row.get("date_of_judgement", ""),
                        "bench": meta["bench"],
                        "act": meta["act"],
                        "headnote": meta["headnote"],
                        "citations": meta["citations"],
                        "casebody": {
                            "data": {
                                "opinions": [
                                    {"type": "majority", "text": meta["judgment"]}
                                ]
                            }
                        },
                        "raw_text": text
                    }
                    jsonl_file.write(json.dumps(case_obj, ensure_ascii=False) + "\n")
                    matched_rows.append({**row.to_dict(), "matched_pdf": pdf_path})
                else:
                    missing_rows.append({**row.to_dict(), "reason": "Extraction failed"})
            else:
                missing_rows.append({**row.to_dict(), "reason": "File not found"})

    if matched_rows:
        pd.DataFrame(matched_rows).to_csv(matches_out, index=False)
    if missing_rows:
        pd.DataFrame(missing_rows).to_csv(missing_out, index=False)

    print(f"✅ Batch {batch_num} completed:")
    print(f"   ✔ rich metadata: {rich_out}")
    print(f"   ✔ matches: {matches_out}")
    print(f"   ✔ missing: {missing_out}")

if __name__ == "__main__":
    main()
