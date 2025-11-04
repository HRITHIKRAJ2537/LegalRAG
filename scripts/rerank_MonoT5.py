#!/usr/bin/env python3
"""
rerank_monoT5.py
Takes JSONL output from BM25 retrieval, loads document content,
reranks using MonoT5 cross-encoder, and outputs top-5 results.
"""

import os
import sys
import json
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from typing import List, Dict, Tuple
import pyserini
from pyserini.search import SimpleSearcher
import argparse

class MonoT5Reranker:
    def __init__(self, model_name='castorini/monot5-base-msmarco'):
        """
        Initialize MonoT5 reranker
        """
        print(f"Loading MonoT5 model: {model_name}")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # MonoT5 uses 'true'/'false' tokens for relevance
        self.token_false_id = self.tokenizer.get_vocab()['▁false']
        self.token_true_id = self.tokenizer.get_vocab()['▁true']
        
    def rerank_batch(self, query: str, docs: List[str]) -> List[float]:
        """
        Rerank a batch of documents for a given query
        Returns relevance scores (higher = more relevant)
        """
        batch_inputs = []
        for doc in docs:
            # MonoT5 input format: "Query: {query} Document: {doc} Relevant:"
            input_text = f"Query: {query} Document: {doc} Relevant:"
            batch_inputs.append(input_text)
        
        # Tokenize batch
        inputs = self.tokenizer(
            batch_inputs, 
            return_tensors='pt', 
            padding=True, 
            truncation=True, 
            max_length=512
        ).to(self.device)
        
        scores = []
        with torch.no_grad():
            # Generate logits for next token (should be 'true' or 'false')
            outputs = self.model(**inputs)
            logits = outputs.logits[:, -1, :]  # Last token logits
            
            # Get probabilities for 'true' vs 'false' tokens
            for i in range(len(batch_inputs)):
                false_score = logits[i, self.token_false_id].item()
                true_score = logits[i, self.token_true_id].item()
                
                # Use probability of 'true' as relevance score
                relevance_score = torch.softmax(
                    torch.tensor([false_score, true_score]), dim=0
                )[1].item()
                scores.append(relevance_score)
        
        return scores

def load_bm25_results(jsonl_path: str) -> List[Dict]:
    """Load BM25 results from JSONL file"""
    results = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line.strip()))
    return results

def get_document_content(doc_id: str, index_path: str) -> str:
    """
    Retrieve document content from Pyserini index using doc_id
    """
    try:
        searcher = SimpleSearcher(index_path)
        doc = searcher.doc(doc_id)
        if doc is None:
            return f"Document {doc_id} not found"
        
        # Get the raw document content
        doc_content = doc.raw()
        
        # Parse JSON if it's in JSON format
        try:
            doc_json = json.loads(doc_content)
            # Try different common fields for document text
            text_fields = ['contents', 'text', 'body', 'content', 'passage']
            for field in text_fields:
                if field in doc_json:
                    return doc_json[field]
            # If no standard field found, return the whole JSON as string
            return str(doc_json)
        except json.JSONDecodeError:
            # If not JSON, return raw content
            return doc_content
            
    except Exception as e:
        print(f"Error retrieving document {doc_id}: {str(e)}")
        return f"Error retrieving document {doc_id}"

def rerank_and_save(jsonl_path: str, index_path: str, output_dir: str, top_k: int = 5):
    """
    Main reranking pipeline
    """
    # Load BM25 results
    print("Loading BM25 results...")
    bm25_results = load_bm25_results(jsonl_path)
    
    if not bm25_results:
        print("No BM25 results found!")
        return
    
    # Get query info from first result
    query_id = bm25_results[0]['query_id']
    query_text = bm25_results[0]['query']
    
    print(f"Processing query {query_id}: {query_text[:100]}...")
    
    # Get document contents
    print("Retrieving document contents...")
    doc_contents = []
    valid_results = []
    
    for result in bm25_results:
        doc_content = get_document_content(result['doc_id'], index_path)
        # Truncate very long documents to avoid memory issues
        doc_content = doc_content[:2000]  # Keep first 2000 chars
        doc_contents.append(doc_content)
        valid_results.append(result)
    
    if not doc_contents:
        print("No valid documents found!")
        return
    
    # Initialize MonoT5 reranker
    print("Initializing MonoT5 reranker...")
    reranker = MonoT5Reranker()
    
    # Rerank documents
    print("Reranking documents...")
    relevance_scores = reranker.rerank_batch(query_text, doc_contents)
    
    # Combine results with new scores
    reranked_results = []
    for i, (result, score, content) in enumerate(zip(valid_results, relevance_scores, doc_contents)):
        reranked_result = {
            'query_id': result['query_id'],
            'query': result['query'],
            'doc_id': result['doc_id'],
            'original_rank': result['rank'],
            'original_score': result['score'],
            'rerank_score': score,
            'document_content': content
        }
        reranked_results.append(reranked_result)
    
    # Sort by rerank score (descending)
    reranked_results.sort(key=lambda x: x['rerank_score'], reverse=True)
    
    # Take top-k
    top_results = reranked_results[:top_k]
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    # Save top-k reranked results as JSONL
    output_path = os.path.join(output_dir, f"{query_id}_reranked_top{top_k}.jsonl")
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, result in enumerate(top_results, 1):
            result['final_rank'] = i
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    print(f"Reranked top-{top_k} results saved to: {output_path}")
    
    # Save readable summary
    summary_path = os.path.join(output_dir, f"{query_id}_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"Query ID: {query_id}\n")
        f.write(f"Query: {query_text}\n")
        f.write("="*80 + "\n\n")
        
        for i, result in enumerate(top_results, 1):
            f.write(f"Rank {i}: {result['doc_id']}\n")
            f.write(f"Rerank Score: {result['rerank_score']:.4f}\n")
            f.write(f"Original Rank: {result['original_rank']}\n")
            f.write(f"Content Preview: {result['document_content'][:200]}...\n")
            f.write("-"*40 + "\n")
    
    print(f"Summary saved to: {summary_path}")
    
    # Print top results
    print(f"\nTop {top_k} reranked results:")
    for i, result in enumerate(top_results, 1):
        print(f"{i}. Doc ID: {result['doc_id']}")
        print(f"   Rerank Score: {result['rerank_score']:.4f}")
        print(f"   Original Rank: {result['original_rank']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Rerank BM25 results using MonoT5')
    parser.add_argument('jsonl_path', help='Path to BM25 JSONL results file')
    parser.add_argument('index_path', help='Path to Pyserini index')
    parser.add_argument('output_dir', help='Output directory for reranked results')
    parser.add_argument('--top_k', type=int, default=5, help='Number of top results to keep (default: 5)')
    
    args = parser.parse_args()
    
    rerank_and_save(args.jsonl_path, args.index_path, args.output_dir, args.top_k)
