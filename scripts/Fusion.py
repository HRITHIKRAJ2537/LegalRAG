import json
import argparse
from typing import List, Tuple, Dict, Any
from collections import defaultdict

def normalize_scores(scores: List[float]) -> List[float]:
    """Min-max normalization."""
    if not scores or len(scores) == 1:
        return [1.0] * len(scores)
    
    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [1.0] * len(scores)
    
    return [(s - min_score) / (max_score - min_score) for s in scores]

def z_score_normalize(scores: List[float]) -> List[float]:
    """Z-score normalization."""
    if not scores or len(scores) == 1:
        return [0.0] * len(scores)
    
    mean_score = sum(scores) / len(scores)
    std_score = (sum((s - mean_score) ** 2 for s in scores) / len(scores)) ** 0.5
    if std_score == 0:
        return [0.0] * len(scores)
    
    return [(s - mean_score) / std_score for s in scores]

def reciprocal_rank_fusion(rankings: List[List[str]], k: int = 60) -> List[Tuple[str, float]]:
    """
    Reciprocal Rank Fusion (RRF).
    rankings: List of document rankings for the same query
    """
    scores = defaultdict(float)
    
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] += 1.0 / (k + rank)
    
    # Sort by RRF score descending
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def linear_combination_fusion(
    bm25_results: List[Tuple[str, float]], 
    bert_results: List[Tuple[str, float]], 
    alpha: float = 0.5
) -> List[Tuple[str, float]]:
    """
    Linear combination fusion: alpha * BM25 + (1-alpha) * BERT
    """
    # Convert to dictionaries for easier lookup
    bm25_dict = dict(bm25_results)
    bert_dict = dict(bert_results)
    
    # Get all unique documents
    all_docs = set(bm25_dict.keys()) | set(bert_dict.keys())
    
    # Normalize scores separately
    bm25_scores = list(bm25_dict.values())
    bert_scores = list(bert_dict.values())
    
    if bm25_scores:
        norm_bm25 = normalize_scores(bm25_scores)
        bm25_norm_dict = dict(zip(bm25_dict.keys(), norm_bm25))
    else:
        bm25_norm_dict = {}
    
    if bert_scores:
        norm_bert = normalize_scores(bert_scores)
        bert_norm_dict = dict(zip(bert_dict.keys(), norm_bert))
    else:
        bert_norm_dict = {}
    
    # Combine scores
    fused_scores = []
    for doc_id in all_docs:
        bm25_score = bm25_norm_dict.get(doc_id, 0.0)
        bert_score = bert_norm_dict.get(doc_id, 0.0)
        combined_score = alpha * bm25_score + (1 - alpha) * bert_score
        fused_scores.append((doc_id, combined_score))
    
    return sorted(fused_scores, key=lambda x: x[1], reverse=True)

def load_results_file(file_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load results from a JSONL file and group by query_id.
    """
    results_by_query = defaultdict(list)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                query_id = data.get('query_id', '00')  # Default to '00' if not found
                results_by_query[query_id].append(data)
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON line: {e}")
                continue
    
    return dict(results_by_query)

def extract_results_data(results: List[Dict[str, Any]], model_type: str) -> List[Tuple[str, float, Dict[str, Any]]]:
    """
    Extract document ID, score, and full data from results.
    Returns list of (doc_id, score, full_data) tuples.
    """
    extracted = []
    
    for result in results:
        # Try different possible field names for document ID
        doc_id = result.get('doc_id') or result.get('passage_id') or result.get('document_id')
        
        # Try different possible field names for score
        score = result.get('score', 0.0)
        
        if doc_id is not None:
            extracted.append((str(doc_id), float(score), result))
    
    return extracted

def create_fused_result(
    doc_id: str, 
    fused_score: float, 
    rank: int, 
    bm25_data: Dict[str, Any] = None, 
    bert_data: Dict[str, Any] = None,
    query_id: str = "00",
    query_text: str = ""
) -> Dict[str, Any]:
    """
    Create a fused result entry.
    """
    # Use the data from whichever model has it, preferring BM25
    base_data = bm25_data if bm25_data else bert_data
    
    fused_result = {
        "query_id": query_id,
        "query": query_text,
        "rank": rank,
        "doc_id": doc_id,
        "passage_id": doc_id,
        "score": fused_score,
        "fused_score": fused_score,
        "passage_text": base_data.get('passage_text', '') if base_data else ''
    }
    
    # Add original scores if available
    if bm25_data:
        fused_result["bm25_score"] = bm25_data.get('score', 0.0)
    if bert_data:
        fused_result["bert_score"] = bert_data.get('score', 0.0)
    
    return fused_result

def fuse_retrieval_results(
    bm25_file: str, 
    bert_file: str, 
    output_file: str, 
    fusion_method: str = "linear",
    alpha: float = 0.5,
    top_k: int = 25
):
    """
    Main function to fuse retrieval results from two models.
    """
    print(f"Loading BM25 results from: {bm25_file}")
    bm25_results = load_results_file(bm25_file)
    
    print(f"Loading BERT results from: {bert_file}")
    bert_results = load_results_file(bert_file)
    
    print(f"Found {len(bm25_results)} queries in BM25 results")
    print(f"Found {len(bert_results)} queries in BERT results")
    
    # Get all unique query IDs
    all_queries = set(bm25_results.keys()) | set(bert_results.keys())
    
    fused_results = []
    
    for query_id in all_queries:
        print(f"\nProcessing query: {query_id}")
        
        # Get results for this query
        bm25_query_results = bm25_results.get(query_id, [])
        bert_query_results = bert_results.get(query_id, [])
        
        # Extract data
        bm25_data = extract_results_data(bm25_query_results, "bm25")
        bert_data = extract_results_data(bert_query_results, "bert")
        
        print(f"  BM25 results: {len(bm25_data)}")
        print(f"  BERT results: {len(bert_data)}")
        
        if not bm25_data and not bert_data:
            print(f"  No results found for query {query_id}")
            continue
        
        # Get query text (from either source)
        query_text = ""
        if bm25_query_results:
            query_text = bm25_query_results[0].get('query', '')
        elif bert_query_results:
            query_text = bert_query_results[0].get('query', '')
        
        # Prepare data for fusion
        bm25_score_tuples = [(doc_id, score) for doc_id, score, _ in bm25_data]
        bert_score_tuples = [(doc_id, score) for doc_id, score, _ in bert_data]
        
        # Create lookup dictionaries for full data
        bm25_full_data = {doc_id: data for doc_id, score, data in bm25_data}
        bert_full_data = {doc_id: data for doc_id, score, data in bert_data}
        
        # Apply fusion method
        if fusion_method == "linear":
            fused_scores = linear_combination_fusion(bm25_score_tuples, bert_score_tuples, alpha)
        elif fusion_method == "rrf":
            # For RRF, we need rankings (ordered lists of doc_ids)
            bm25_ranking = [doc_id for doc_id, _ in sorted(bm25_score_tuples, key=lambda x: x[1], reverse=True)]
            bert_ranking = [doc_id for doc_id, _ in sorted(bert_score_tuples, key=lambda x: x[1], reverse=True)]
            fused_scores = reciprocal_rank_fusion([bm25_ranking, bert_ranking])
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        # Take top-k results
        top_fused = fused_scores[:top_k]
        
        print(f"  Fused results: {len(top_fused)} (limited to top-{top_k})")
        
        # Create fused result entries
        for rank, (doc_id, fused_score) in enumerate(top_fused, 1):
            fused_result = create_fused_result(
                doc_id=doc_id,
                fused_score=fused_score,
                rank=rank,
                bm25_data=bm25_full_data.get(doc_id),
                bert_data=bert_full_data.get(doc_id),
                query_id=query_id,
                query_text=query_text
            )
            fused_results.append(fused_result)
    
    # Write results to output file
    print(f"\nWriting {len(fused_results)} fused results to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in fused_results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    print("Fusion complete!")

def main():
    parser = argparse.ArgumentParser(description="Fuse retrieval results from BM25 and LegalBERT models")
    parser.add_argument("bm25_file", help="Path to BM25 results file (JSONL format)")
    parser.add_argument("bert_file", help="Path to LegalBERT results file (JSONL format)")
    parser.add_argument("output_file", help="Path to output fused results file (JSONL format)")
    parser.add_argument("--fusion_method", choices=["linear", "rrf"], default="linear",
                       help="Fusion method to use (default: linear)")
    parser.add_argument("--alpha", type=float, default=0.5,
                       help="Alpha parameter for linear combination (default: 0.5)")
    parser.add_argument("--top_k", type=int, default=25,
                       help="Number of top results to keep (default: 25)")
    
    args = parser.parse_args()
    
    fuse_retrieval_results(
        bm25_file=args.bm25_file,
        bert_file=args.bert_file,
        output_file=args.output_file,
        fusion_method=args.fusion_method,
        alpha=args.alpha,
        top_k=args.top_k
    )

if __name__ == "__main__":
    main()