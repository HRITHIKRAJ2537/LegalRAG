# LegalRAG

LegalRAG is a **Retrieval-Augmented Generation (RAG)** system for legal case law. It combines **BM25**, **LegalBERT**, and hybrid retrieval strategies to provide enriched, context-aware legal information via a FastAPI backend.

---

## Features

- **BM25 and LegalBERT-based retrieval** for accurate legal document search
- **Hybrid retrieval** combining BM25 and LegalBERT using fusion strategies
- **Knowledge base enrichment** using DuckDB for enhanced context
- **FastAPI backend** with RESTful API endpoints
- **Structured JSON outputs** for downstream analysis

---

## Repository Structure
```
LegalRAG/
├── backend/              # Main backend code
│   ├── scripts/          # Supporting scripts
│   └── LegalBert/        # LegalBERT inference code
├── notebooks/            # Jupyter notebooks (optional)
├── data/                 # Large datasets (gitignored)
├── input/                # User input queries
├── output/               # Generated outputs (gitignored)
├── indexes/              # BM25/FAISS indexes (gitignored)
├── images/               # Images and diagrams
├── server.py         # FastAPI server
├── requirements.txt      # Python dependencies
├── README.md
└── .gitignore

```

---

## Setup

### 1. Clone the Repository
```bash
git clone <repo_url>
cd LegalRAG
```

### 2. Create a Conda Environment (Recommended)
```bash
conda create -n legalrag python=3.11
conda activate legalrag
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Place Large Data Files

Ensure the following files are in place:

- `data/passages.duckdb` - DuckDB knowledge base
- `indexes/` - BM25 indexes
- `LegalBert/index/index/` - LegalBERT FAISS index

**Note:** Large datasets and outputs are not included in the repository due to size constraints.

---

## Usage

### Run the Backend Server
```bash
uvicorn server:app --reload
```

The backend will start at `http://127.0.0.1:8000`

### Submit Queries via API

**Endpoint:** `POST /submit_query`

#### Example: Python Request
```python
import requests

url = "http://127.0.0.1:8000/submit_query"
data = {
    "query": "Example legal query",
    "jurisdiction": "us",
    "retrieval_model": "hybrid"
}

response = requests.post(url, json=data)
print(response.json())
```

#### Parameters

- **`retrieval_model`**: `"bm25"`, `"legalbert"`, or `"hybrid"`
- **`jurisdiction`**: `"us"`, `"in"`, or `"indian"`

---

## Running Scripts Manually

### BM25 Retrieval
```bash
python backend/scripts/bm25_retrieval.py <query.tsv> <index_path> <output_dir>
```

### LegalBERT Retrieval
```bash
python backend/LegalBert/Inference.py \
    --index <index_path> \
    --model jhu-clsp/LegalBERT-DPR-CLERC-ft \
    --queries <query.tsv> \
    --outdir <output_dir>
```

### Enrichment
```bash
python backend/scripts/enrich_results.py \
    <retrieved.jsonl> data/passages.duckdb passages <output_path>
```

### Fusion (Hybrid)
```bash
python backend/scripts/Fusion.py \
    <bm25_enriched.jsonl> <legalbert_enriched.jsonl> <fusion_output.jsonl> \
    --fusion_method linear --alpha 0.5 --top_k 25
```

---

## Notes

- Ensure all paths in `server.py` point to the correct locations for data, indexes, and output folders
- The `/submit_query` endpoint automatically handles query submission, retrieval, enrichment, and fusion
- Use `.gitignore` to prevent committing large datasets, caches, and temporary files

---

## References

- [BM25 Retrieval](https://en.wikipedia.org/wiki/Okapi_BM25)
- [LegalBERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased)
- [DuckDB](https://duckdb.org/)
- [FastAPI](https://fastapi.tiangolo.com/)