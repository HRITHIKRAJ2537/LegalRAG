import os
import csv
import uuid
import subprocess
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# === Settings ===
INPUT_DIR = "input"
OUTPUT_DIR = "output"

# Organized output directories
BM25_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "bm25")
LEGALBERT_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "LegalBert")
ENRICHED_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Enriched")
FUSION_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Fusion")

BM25_INDEX_PATHS = {
    "us": "indexes/bm25_clerc_full",
    "in": "indexes/bm25_Indian",
    "indian": "indexes/bm25_Indian"
}
BM25_SCRIPT_PATH = "scripts/bm25_retrieval.py"

LEGALBERT_INDEX_PATHS = {
    "us": "LegalBert/index/index/ivfpq_full.faiss",
    "in": "LegalBert/index/index/ivfpq_full-Indian.faiss",
    "indian": "LegalBert/index/index/ivfpq_full-Indian.faiss"
}
LEGALBERT_MODEL = "jhu-clsp/LegalBERT-DPR-CLERC-ft"
LEGALBERT_SCRIPT_PATH = "LegalBert/Inference.py"

DUCKDB_PATH = "data/passages.duckdb"
DUCKDB_TABLE = "passages"
ENRICH_SCRIPT = "scripts/enrich_results.py"

FUSION_SCRIPT = "scripts/Fusion.py"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for directory in [INPUT_DIR, BM25_OUTPUT_DIR, LEGALBERT_OUTPUT_DIR, ENRICHED_OUTPUT_DIR, FUSION_OUTPUT_DIR]:
    os.makedirs(directory, exist_ok=True)


class QueryRequest(BaseModel):
    query: str
    query_id: str | None = None
    jurisdiction: str
    retrieval_model: str


@app.post("/submit_query")
def submit_query(request: QueryRequest):
    query_id = request.query_id or str(uuid.uuid4())
    jurisdiction = request.jurisdiction.lower()
    retrieval_model = request.retrieval_model.lower()

    print(f"\n[INFO] ====== Processing Query ======")
    print(f"[INFO] Query ID: {query_id}")
    print(f"[INFO] Jurisdiction: {jurisdiction}")
    print(f"[INFO] Retrieval Model: {retrieval_model}")
    print("=====================================\n")

    if jurisdiction not in BM25_INDEX_PATHS:
        raise HTTPException(status_code=400, detail=f"Invalid jurisdiction: {jurisdiction}. Supported: {list(BM25_INDEX_PATHS.keys())}")

    bm25_index = BM25_INDEX_PATHS[jurisdiction]
    legalbert_index = LEGALBERT_INDEX_PATHS[jurisdiction]

    query_tsv_path = os.path.join(INPUT_DIR, f"{query_id}.tsv")
    with open(query_tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([query_id, request.query])
    print(f"[INFO] Saved query to: {query_tsv_path}")

    enriched_bm25_files, enriched_lb_files, fused_files = [], [], []
    fused_contents, external_responses = [], []

    # === BM25 Retrieval ===
    if retrieval_model in ["bm25", "hybrid"]:
        try:
            print("\n[INFO] --- Running BM25 Retrieval ---")
            bm25_cmd = ["python", BM25_SCRIPT_PATH, query_tsv_path, bm25_index, BM25_OUTPUT_DIR]
            result = subprocess.run(bm25_cmd, check=True, capture_output=True, text=True)
            print(result.stdout)
            print("[INFO] BM25 completed successfully.")
        except subprocess.CalledProcessError as e:
            print("[ERROR] BM25 failed:\n", e.stderr)
            raise HTTPException(status_code=500, detail=f"BM25 failed: {e.stderr}")

        bm25_file = f"{query_id}.jsonl"
        bm25_path = os.path.join(BM25_OUTPUT_DIR, bm25_file)
        if os.path.exists(bm25_path):
            output_path = os.path.join(ENRICHED_OUTPUT_DIR, f"bm25_enriched_{bm25_file}")
            try:
                print("[INFO] Enriching BM25 results...")
                subprocess.run(["python", ENRICH_SCRIPT, bm25_path, DUCKDB_PATH, DUCKDB_TABLE, output_path],
                               check=True, capture_output=True, text=True)
                enriched_bm25_files.append(output_path)
                print(f"[INFO] BM25 enriched and saved: {output_path}")
            except subprocess.CalledProcessError as e:
                raise HTTPException(status_code=500, detail=f"BM25 enrichment failed: {e.stderr}")

    # === LegalBERT Retrieval ===
    if retrieval_model in ["legalbert", "hybrid"]:
        try:
            print("\n[INFO] --- Running LegalBERT Retrieval ---")
            lb_cmd = [
                "python", LEGALBERT_SCRIPT_PATH,
                "--index", legalbert_index,
                "--model", LEGALBERT_MODEL,
                "--queries", query_tsv_path,
                "--topk", "20",
                "--nprobe", "256",
                "--normalize",
                "--outdir", LEGALBERT_OUTPUT_DIR
            ]
            result = subprocess.run(lb_cmd, check=True, capture_output=True, text=True)
            print(result.stdout)
            print("[INFO] LegalBERT completed successfully.")
        except subprocess.CalledProcessError as e:
            print("[ERROR] LegalBERT failed:\n", e.stderr)
            raise HTTPException(status_code=500, detail=f"LegalBERT failed: {e.stderr}")

        lb_file = f"{query_id}.jsonl"
        lb_path = os.path.join(LEGALBERT_OUTPUT_DIR, lb_file)
        if os.path.exists(lb_path):
            output_path = os.path.join(ENRICHED_OUTPUT_DIR, f"legalbert_enriched_{lb_file}")
            try:
                print("[INFO] Enriching LegalBERT results...")
                subprocess.run(["python", ENRICH_SCRIPT, lb_path, DUCKDB_PATH, DUCKDB_TABLE, output_path],
                               check=True, capture_output=True, text=True)
                enriched_lb_files.append(output_path)
                print(f"[INFO] LegalBERT enriched and saved: {output_path}")
            except subprocess.CalledProcessError as e:
                raise HTTPException(status_code=500, detail=f"LegalBERT enrichment failed: {e.stderr}")

    # === Fusion (for hybrid) ===
    if retrieval_model == "hybrid":
        print("\n[INFO] --- Performing Hybrid Fusion ---")
        bm25_enriched = os.path.join(ENRICHED_OUTPUT_DIR, f"bm25_enriched_{query_id}.jsonl")
        lb_enriched = os.path.join(ENRICHED_OUTPUT_DIR, f"legalbert_enriched_{query_id}.jsonl")

        if os.path.exists(bm25_enriched) and os.path.exists(lb_enriched):
            fusion_output_path = os.path.join(FUSION_OUTPUT_DIR, f"fused_{query_id}.jsonl")
            try:
                subprocess.run([
                    "python", FUSION_SCRIPT,
                    bm25_enriched, lb_enriched, fusion_output_path,
                    "--fusion_method", "linear",
                    "--alpha", "0.5",
                    "--top_k", "25"
                ], check=True, capture_output=True, text=True)
                fused_files.append(fusion_output_path)
                print(f"[INFO] Fusion completed. Output: {fusion_output_path}")
            except subprocess.CalledProcessError as e:
                print("[ERROR] Fusion failed:\n", e.stderr)
                raise HTTPException(status_code=500, detail=f"Fusion failed: {e.stderr}")

            # Show top 5 reranked results
            if os.path.exists(fusion_output_path):
                with open(fusion_output_path, "r", encoding="utf-8") as f:
                    fused_content = [json.loads(line) for line in f]
                    fused_contents.append(fused_content)
                print("\n[DEBUG] ====== Top 5 Fused Results ======")
                for i, item in enumerate(fused_content[:5], start=1):
                    print(f"{i}. Score: {item.get('score')} | DocID: {item.get('doc_id')} | Snippet: {item.get('text', '')[:150]}...")
                print("[DEBUG] ==================================\n")

                # Send fused results to Scarlett API
                try:
                    print("[INFO] Sending fused results to Scarlett API...")
                    with open(fusion_output_path, "rb") as f:
                        files = {"file": (os.path.basename(fusion_output_path), f, "application/jsonl")}
                        response = requests.post(
                            "https://scarlett-uninsinuating-nonsyntonically.ngrok-free.app/process",
                            files=files
                        )
                    response.raise_for_status()
                    response_data = response.json()
                    external_responses.append(response_data)
                    print("\n[DEBUG] ====== RESPONSE FROM SCARLETT API ======")
                    print(json.dumps(response_data, indent=2))
                    print("[DEBUG] ====== END OF SCARLETT API RESPONSE ======\n")
                except Exception as e:
                    print(f"[ERROR] Failed to send fused file: {str(e)}")
        else:
            print("[WARN] Missing one or both enriched files for hybrid fusion.")

    # === Send to external API for BM25 or LegalBERT ===
    if retrieval_model in ["bm25", "legalbert"]:
        try:
            print(f"\n[INFO] Sending {retrieval_model.upper()} enriched results to Scarlett API...")
            if retrieval_model == "bm25" and enriched_bm25_files:
                file_to_send = enriched_bm25_files[0]
            elif retrieval_model == "legalbert" and enriched_lb_files:
                file_to_send = enriched_lb_files[0]
            else:
                print(f"[WARN] No enriched file found for {retrieval_model}.")
                file_to_send = None

            if file_to_send:
                with open(file_to_send, "r", encoding="utf-8") as f:
                    content = [json.loads(line) for line in f]
                    fused_contents.append(content)
                    print("\n[DEBUG] ====== Top 5 Retrieved Results ======")
                    for i, item in enumerate(content[:5], start=1):
                        print(f"{i}. Score: {item.get('score')} | ID: {item.get('doc_id')} | Text: {item.get('text', '')[:150]}...")
                    print("[DEBUG] ======================================\n")

                with open(file_to_send, "rb") as f:
                    files = {"file": (os.path.basename(file_to_send), f, "application/jsonl")}
                    response = requests.post(
                        "https://scarlett-uninsinuating-nonsyntonically.ngrok-free.app/process",
                        files=files
                    )
                response.raise_for_status()
                response_data = response.json()
                external_responses.append(response_data)

                print("\n[DEBUG] ====== RESPONSE FROM SCARLETT API ======")
                #print(json.dumps(response_data, indent=2))
                print("[DEBUG] ====== END OF SCARLETT API RESPONSE ======\n")

                if "legal_brief" in response_data:
                    llm_generated = {
                        "legal_brief": response_data["legal_brief"],
                        "brief_length": response_data.get("brief_length", len(response_data["legal_brief"])),
                        "external_job_id": response_data.get("job_id"),
                        "results_count": response_data.get("results_count")
                    }

        except Exception as e:
            print(f"[ERROR] Failed to send {retrieval_model} results: {str(e)}")

    # === Return ===
    return_data = {
        "status": "submitted",
        "query_id": query_id,
        "query": request.query,
        "jurisdiction": jurisdiction,
        "retrieval_model": retrieval_model,
        "bm25_enriched_files": enriched_bm25_files,
        "legalbert_enriched_files": enriched_lb_files,
        "fused_files": fused_files,
        "fused_contents": fused_contents,
        "external_responses": external_responses,
    }

    if "llm_generated" in locals():
        return_data["llm_generated"] = llm_generated

    print(f"\n[INFO] Query {query_id} completed successfully.\n")
    return return_data
