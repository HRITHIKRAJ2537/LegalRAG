import os
import pandas as pd
import json
import pdfplumber
import re
import spacy
from datetime import datetime
import dateutil.parser

# Configuration
METADATA_FILE = r"Indian/archive/judgments.csv"
PDF_BASE_DIR = r"Indian/archive/pdfs"
OUTPUT_DIR = r"Indian/archive/processed_batches"
BATCH_SIZE = 500
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load spacy model for NER (install with: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None
    print("Warning: spaCy model not found. Install with: python -m spacy download en_core_web_sm")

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

def extract_parties_with_ner(text):
    """Extract parties using Named Entity Recognition"""
    if not nlp:
        return "", ""
    
    # Look for sections with party information
    sections = ["APPELLANT", "PETITIONER", "RESPONDENT", "PLAINTIFF", "DEFENDANT"]
    parties = {}
    
    for section in sections:
        pattern = rf'{section}[:\s]+(.*?)(?=\n(?:[A-Z\s]+:|$))'
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            party_text = match.group(1).strip()
            # Use NER to extract person/organization names
            doc = nlp(party_text)
            names = [ent.text for ent in doc.ents if ent.label_ in ["PERSON", "ORG"]]
            if names:
                parties[section.lower()] = " & ".join(names[:3])  # Limit to 3 names
    
    return parties.get("petitioner", parties.get("appellant", "")), parties.get("respondent", "")

def extract_parties_with_patterns(text):
    """Extract parties using improved regex patterns"""
    petitioner = ""
    respondent = ""
    
    # Multiple pattern approaches
    patterns = [
        # Standard format with colons
        (r'(?:PETITIONER|APPELLANT)[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))', 'petitioner'),
        (r'(?:RESPONDENT|DEFENDANT)[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))', 'respondent'),
        
        # Format with "Vs." or "v."
        (r'(.*?)\s+(?:vs?\.?)\s+(.*?)(?=\n|$)', 'vs_format'),
        
        # Case title format at beginning
        (r'^(.*?)\s+(?:vs?\.?)\s+(.*?)(?:\n|$)', 'title_format'),
        
        # Between specific markers
        (r'(?:Between|BETWEEN)[:\s]+(.*?)(?:AND|And|and)\s+(.*?)(?:\n|$)', 'between_format')
    ]
    
    for pattern, format_type in patterns:
        matches = re.finditer(pattern, text, re.IGNORECASE | re.DOTALL | re.MULTILINE)
        for match in matches:
            if format_type in ['vs_format', 'title_format', 'between_format']:
                if not petitioner:
                    petitioner = clean_party_name(match.group(1))
                if not respondent:
                    respondent = clean_party_name(match.group(2))
            elif format_type == 'petitioner' and not petitioner:
                petitioner = clean_party_name(match.group(1))
            elif format_type == 'respondent' and not respondent:
                respondent = clean_party_name(match.group(1))
            
            if petitioner and respondent:
                break
        
        if petitioner and respondent:
            break
    
    return petitioner, respondent

def clean_party_name(name):
    """Clean and normalize party names"""
    if not name:
        return ""
    
    # Remove common suffixes and prefixes
    name = re.sub(r'\b(?:Ltd\.?|Limited|Pvt\.?|Private|Inc\.?|Corporation|Corp\.?|Co\.?)\b', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\b(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Prof\.?)\b', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\b(?:Shri|Smt\.?|Kumari)\b', '', name, flags=re.IGNORECASE)
    
    # Remove extra whitespace and newlines
    name = ' '.join(name.split())
    
    # Limit length
    if len(name) > 200:
        name = name[:200] + "..."
    
    return name.strip()

def extract_date_advanced(text):
    """Extract judgment date using multiple approaches"""
    # Pattern 1: Standard label format
    date_patterns = [
        r'DATE\s+OF\s+JUDGMENT[:\s]+([\d\-\/\.]+)',
        r'JUDGMENT\s+DATE[:\s]+([\d\-\/\.]+)',
        r'DECIDED\s+ON[:\s]+([\d\-\/\.]+)',
        r'PRONOUNCED\s+ON[:\s]+([\d\-\/\.]+)',
    ]
    
    for pattern in date_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                parsed_date = dateutil.parser.parse(match.group(1), fuzzy=True)
                return parsed_date.strftime("%Y-%m-%d")
            except:
                continue
    
    # Pattern 2: Common date formats in text
    date_formats = [
        r'(\d{1,2}[-/\.]\d{1,2}[-/\.]\d{4})',
        r'(\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2})',
        r'(\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})',
    ]
    
    for pattern in date_formats:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                parsed_date = dateutil.parser.parse(match, fuzzy=True)
                if 1950 <= parsed_date.year <= 2025:  # Reasonable range for judgments
                    return parsed_date.strftime("%Y-%m-%d")
            except:
                continue
    
    return ""

def extract_bench_advanced(text):
    """Extract bench information using improved patterns"""
    patterns = [
        r'BENCH[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))',
        r'CORAM[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))',
        r'BEFORE[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))',
        r'HON\'?BLE\s+(?:MR\.|MS\.)?\s*JUSTICE[S]?\s+(.*?)(?=\n|$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            bench_text = match.group(1).strip()
            # Clean up the text
            bench_text = re.sub(r'(?:BENCH[:\s]*)+', '', bench_text, flags=re.IGNORECASE)
            bench_text = ' '.join(bench_text.split())
            if len(bench_text) > 500:
                bench_text = bench_text[:500] + "..."
            return bench_text
    
    return ""

def extract_act_advanced(text):
    """Extract act information using improved patterns"""
    patterns = [
        r'ACT[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))',
        r'UNDER[:\s]+(?:SECTION|ACT|ARTICLE)\s+(.*?)(?=\n(?:[A-Z\s]{5,}:|$))',
        r'(?:SECTION|ARTICLE)\s+(\d+.*?)(?:\s+of\s+.*?(?:ACT|CODE|CONSTITUTION).*?)(?=\n|$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            act_text = match.group(1).strip()
            act_text = ' '.join(act_text.split())
            if len(act_text) > 300:
                act_text = act_text[:300] + "..."
            return act_text
    
    return ""

def extract_headnote_advanced(text):
    """Extract headnote using improved patterns"""
    patterns = [
        r'HEADNOTE[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|JUDGMENT|ORDER))',
        r'BRIEF[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|JUDGMENT|ORDER))',
        r'GIST[:\s]+(.*?)(?=\n(?:[A-Z\s]{5,}:|JUDGMENT|ORDER))',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            headnote_text = match.group(1).strip()
            headnote_text = ' '.join(headnote_text.split())
            if len(headnote_text) > 1000:
                headnote_text = headnote_text[:1000] + "..."
            return headnote_text
    
    return ""

def parse_metadata_from_text(text):
    fields = {}
    
    # Normalize line breaks
    norm_text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Extract parties using both NER and pattern-based approaches
    if nlp:
        ner_petitioner, ner_respondent = extract_parties_with_ner(norm_text)
    else:
        ner_petitioner, ner_respondent = "", ""
    
    pattern_petitioner, pattern_respondent = extract_parties_with_patterns(norm_text)
    
    # Use NER results if available, otherwise use pattern results
    fields["petitioner"] = ner_petitioner or pattern_petitioner
    fields["respondent"] = ner_respondent or pattern_respondent
    
    # Extract other metadata using advanced methods
    fields["date_of_judgment"] = extract_date_advanced(norm_text)
    fields["bench"] = extract_bench_advanced(norm_text)
    fields["act"] = extract_act_advanced(norm_text)
    fields["headnote"] = extract_headnote_advanced(norm_text)
    
    # Keep your working citations extraction logic unchanged
    citation_label_match = re.search(r'CITATION:\s*(.*?)(?:\n[A-Z ]{2,}?:|\n\n)', norm_text + '\n\n', re.S | re.I)
    if citation_label_match:
        citations_raw = citation_label_match.group(1).strip()
        citations = re.split(r'\s{2,}|[,;]\s*', citations_raw)
        citations = [c.strip() for c in citations if c.strip()]
        fields["citations"] = citations
    else:
        citations = re.findall(r'(\d{4} [A-Z]{2,} \d+|\b[A-Z][a-zA-Z.]* v\. [A-Z][a-zA-Z.]*\b)', norm_text)
        fields["citations"] = citations
    
    # Extract judgment text
    judgment_match = re.search(r'(?:JUDGMENT:|ORDER:)(.*)', norm_text, re.S | re.I)
    if judgment_match:
        fields["judgment"] = judgment_match.group(1).strip()
    else:
        headnote_pos = norm_text.lower().find('headnote:')
        if headnote_pos != -1:
            fields["judgment"] = norm_text[headnote_pos + 9:].strip()
        else:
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
