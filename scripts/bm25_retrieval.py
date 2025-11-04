import os
import sys
import csv
import json
import subprocess
import tempfile

def load_queries(queries_tsv_path):
    """
    Loads queries from a TSV file. The file should have lines in the format:
    query_id<TAB>query_text

    Args:
        queries_tsv_path (str): The path to the .tsv file containing queries.

    Returns:
        list: A list of tuples, where each tuple is (query_id, query_text).
    """
    queries = []
    with open(queries_tsv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            if len(row) >= 2:
                query_id, query_text = row[0], row[1]
                queries.append((query_id, query_text))
    return queries

def run_bm25_for_query(query_id, query_text, index_path, hits=25):
    """
    Runs a BM25 search for a single query using Pyserini.

    Args:
        query_id (str): A unique identifier for the query.
        query_text (str): The text of the query.
        index_path (str): Path to the Pyserini index.
        hits (int): The number of search results to retrieve.

    Returns:
        tuple: A tuple containing:
            - str: The path to the temporary TREC output file (caller must delete).
            - list: A list of strings, each representing a line of the TREC output.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False, encoding='utf-8') as tf:
        tf.write(f"{query_id}\t{query_text}\n")
        temp_query_path = tf.name

    with tempfile.NamedTemporaryFile(mode='r', suffix='.trec', delete=False, encoding='utf-8') as of:
        temp_trec_path = of.name

    try:
        cmd = [
            "python", "-m", "pyserini.search.lucene",
            "--index", index_path,
            "--topics", temp_query_path,
            "--output", temp_trec_path,
            "--bm25",
            "--hits", str(hits)
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        with open(temp_trec_path, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]

    finally:
        os.unlink(temp_query_path)

    return temp_trec_path, lines

def parse_trec_lines(trec_lines, query_id, query_text):
    """
    Parses raw TREC-formatted lines into a list of structured dictionaries.

    Args:
        trec_lines (list): A list of TREC-formatted result strings.
        query_id (str): The ID of the query.
        query_text (str): The text of the query.

    Returns:
        list: A list of dictionaries, each representing a search result.
    """
    results = []
    for line in trec_lines:
        parts = line.split()
        if len(parts) < 6:
            continue
        
        docid, rank, score = parts[2], parts[3], parts[4]
        obj = {
            "query_id": query_id,
            "query": query_text,
            "doc_id": docid,
            "rank": int(rank),
            "score": float(score)
        }
        results.append(obj)
    return results

def save_trec(lines, output_path):
    """Saves a list of lines to a file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + "\n")

def save_jsonl(results_list, output_path):
    """Saves a list of result dictionaries to a JSONL file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results_list:
            f.write(json.dumps(result) + "\n")

def main():
    """
    Main execution function for batch processing queries from a file.
    """
    if len(sys.argv) != 4:
        print("Usage: python batch_search_script.py QUERIES_TSV_PATH INDEX_PATH OUTPUT_DIR")
        print("Example: python batch_search_script.py /path/to/queries.tsv /path/to/index /output/dir")
        sys.exit(1)

    queries_tsv_path = sys.argv[1]
    index_path = sys.argv[2]
    output_dir = sys.argv[3]

    os.makedirs(output_dir, exist_ok=True)

    # Load all queries from the specified file
    all_queries = load_queries(queries_tsv_path)
    if not all_queries:
        print(f"No queries found in {queries_tsv_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(all_queries)} queries. Starting batch processing...")

    for query_id, query_text in all_queries:
        print(f"\nProcessing query ID: {query_id}...")
        temp_trec_path = None
        try:
            # Perform the search for the current query
            temp_trec_path, trec_lines = run_bm25_for_query(query_id, query_text, index_path, hits=25)

            # Save the raw TREC output
            trec_out_path = os.path.join(output_dir, f"{query_id}.trec")
            save_trec(trec_lines, trec_out_path)
            print(f"  - TREC results saved to {trec_out_path}")

            # Parse and save the results in JSONL format
            json_results = parse_trec_lines(trec_lines, query_id, query_text)
            jsonl_out_path = os.path.join(output_dir, f"{query_id}.jsonl")
            save_jsonl(json_results, jsonl_out_path)
            print(f"  - JSONL results saved to {jsonl_out_path}")

        except subprocess.CalledProcessError as e:
            print(f"  - Pyserini search failed for query {query_id}: {e.stderr}", file=sys.stderr)
        except Exception as e:
            print(f"  - An unexpected error occurred for query {query_id}: {e}", file=sys.stderr)
        finally:
            # Clean up the temporary TREC file
            if temp_trec_path and os.path.exists(temp_trec_path):
                os.unlink(temp_trec_path)

    print("\nBatch processing complete.")

if __name__ == "__main__":
    main()
