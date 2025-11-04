#!/usr/bin/env python3
import argparse
import faiss
import numpy as np
import torch
import json
import csv
import os
from transformers import AutoTokenizer, AutoModel
from typing import List, Tuple


def load_model(model_name: str):
    print(f"[INFO] Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return tokenizer, model


def encode_query(query: str, tokenizer, model, normalize: bool = True) -> np.ndarray:
    inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=512)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        # CLS token embedding
        emb = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)

    if normalize:
        faiss.normalize_L2(emb)
    return emb


def search_index(index_path: str, qvec: np.ndarray, topk: int = 20, nprobe: int = 256) -> Tuple[List[int], List[float]]:
    index = faiss.read_index(index_path)
    index.nprobe = nprobe
    D, I = index.search(qvec, topk)
    return I[0].tolist(), D[0].tolist()


def load_queries(queries_tsv: str):
    queries = []
    with open(queries_tsv, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                query_id, query_text = row[0], row[1]
                queries.append((query_id, query_text))
    return queries


def main():
    parser = argparse.ArgumentParser(description="Batch FAISS search with LegalBERT CLERC-ft")
    parser.add_argument("--index", required=True, help="Path to ivfpq_full.faiss")
    parser.add_argument("--model", required=True, help="HuggingFace model name or path")
    parser.add_argument("--queries", required=True, help="TSV file with queries (query_id<TAB>query_text)")
    parser.add_argument("--topk", type=int, default=20, help="Number of hits per query")
    parser.add_argument("--nprobe", type=int, default=256, help="nprobe for FAISS search")
    parser.add_argument("--normalize", action="store_true", help="L2 normalize vectors")
    parser.add_argument("--outdir", default="results", help="Output directory for JSONL results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    tokenizer, model = load_model(args.model)
    all_queries = load_queries(args.queries)

    if not all_queries:
        print(f"[ERROR] No queries found in {args.queries}")
        return

    print(f"[INFO] Loaded {len(all_queries)} queries. Running searches...")

    for query_id, query_text in all_queries:
        print(f"\n[QUERY] {query_id}: {query_text}")
        qvec = encode_query(query_text, tokenizer, model, normalize=args.normalize)
        ids, dists = search_index(args.index, qvec, topk=args.topk, nprobe=args.nprobe)

        results = []
        for rank, (pid, dist) in enumerate(zip(ids, dists), start=1):
            print(f"{rank:02d}  PassageID={pid}  Distance={dist:.4f}")
            results.append({
                "query_id": query_id,
                "query": query_text,
                "rank": rank,
                "doc_id": str(pid),
                "score": float(dist)
            })

        # Save per-query JSONL file
        out_path = os.path.join(args.outdir, f"{query_id}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"[INFO] Results saved to {out_path}")

    print("\n[INFO] Batch processing complete.")


if __name__ == "__main__":
    main()
