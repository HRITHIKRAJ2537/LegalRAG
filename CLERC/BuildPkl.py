import pandas as pd
import pickle
import ast
import re

def extract_citation_list(cell):
    # Try to parse as a Python list
    try:
        result = ast.literal_eval(cell)
        if isinstance(result, list):
            return [str(x).strip() for x in result if x and isinstance(x, str)]
    except Exception:
        pass
    # Fallback: Use regex to extract quoted substrings
    # Handles cells like: "['A. v. B', 'C. v. D', '1957 SCR 930']"
    matches = re.findall(r"'([^']+)'", cell)
    if matches:
        return [m.strip() for m in matches if len(m.strip()) > 2]
    return []

def build_cites2did(tsv_path, pkl_path):
    df = pd.read_csv(tsv_path, sep='\t', header=None, names=['case_id', 'text', 'citations'], quoting=3, on_bad_lines='skip')

    cite_to_did = {}
    valid_rows = 0

    for _, row in df.iterrows():
        case_id = str(row['case_id'])
        citations_raw = str(row['citations']).strip()
        if not citations_raw or citations_raw in ['[]', 'nan', '']:
            continue

        citelist = extract_citation_list(citations_raw)
        if citelist:
            valid_rows += 1
            for cite in citelist:
                cite_to_did[cite] = case_id

    print(f"{valid_rows} rows have at least one citation")
    with open(pkl_path, 'wb') as f:
        pickle.dump(cite_to_did, f)
    print(f"✅ Saved {len(cite_to_did)} citation->docid pairs to {pkl_path}")
    print("Sample citation keys:", list(cite_to_did.keys())[:10])

if __name__ == "__main__":
    tsv_path = "Indian/archive/processed_output/collection.majority_only=True.tsv"
    pkl_path = "Indian/archive/processed_output/cites2did.pkl"
    build_cites2did(tsv_path, pkl_path)
