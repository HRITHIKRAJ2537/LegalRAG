# enrich_results.py
import json
import duckdb
import sys
import os

def fetch_passage_text_duckdb(pid, duckdb_conn, table_name="passages"):
    """Fetch passage text by passage ID from DuckDB."""
    query = f"SELECT text FROM {table_name} WHERE pid = ?"
    result = duckdb_conn.execute(query, [str(pid)]).fetchone()
    return result[0] if result else None


def enrich_file(input_jsonl, duckdb_path, table_name, output_jsonl):
    """Enrich a single JSONL file by replacing passage IDs with passage text."""
    results = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    conn = duckdb.connect(duckdb_path)

    enriched = []
    for res in results:
        pid = res.get("doc_id") or res.get("pid")
        if not pid:
            continue

        passage_text = fetch_passage_text_duckdb(pid, conn, table_name)
        if passage_text:
            enriched_item = res.copy()
            enriched_item["passage_id"] = pid
            enriched_item["passage_text"] = passage_text
            enriched.append(enriched_item)

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for item in enriched:
            f.write(json.dumps(item) + "\n")

    return output_jsonl, len(enriched)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python enrich_results.py <input_jsonl> <duckdb_file> <table_name> [output_jsonl]")
        sys.exit(1)

    input_jsonl = sys.argv[1]
    duckdb_path = sys.argv[2]
    table_name = sys.argv[3]
    output_jsonl = sys.argv[4] if len(sys.argv) > 4 else "enriched_output.jsonl"

    out_path, count = enrich_file(input_jsonl, duckdb_path, table_name, output_jsonl)
    print(f"[INFO] Enriched {count} results saved to {out_path}")
