from datasets import load_from_disk
import pandas as pd
from tqdm import tqdm
import pickle
from time import time
import re
from data_utils import extract_citations, build_collection, match_by_token_overlap, clean_cstr
import random
import numpy as np
fdq = chr(8220)
bdq = chr(8221)
random.seed(42)

def find_long_p(text, p):
    res = []
    for m in re.finditer(p, text):
        words = text[m.start():m.end()].split()
        if len(words) >= 5:
            res.append((m.start(), m.end()))
    return res

def extract_dq_from_doc(text, cites, window=300, small_window=150):
    p = f'(?<={fdq})(.*?)(?={bdq})'
    quotes_idx = find_long_p(text, p)
    if len(quotes_idx) == 0:
        return None
    cites_indices = []
    for c in cites:
        try:
            cites_indices.append(text.index(c))
        except ValueError:
            # skip citation not found in text
            cites_indices.append(-1)
    indices = np.argsort(cites_indices)
    cites_indices = [cites_indices[i] for i in indices]
    cites = [cites[i] for i in indices]
    i, j = 0, 0
    found_pairs = {}
    def find_dis(cite, quote_start, quote_end):
        return min(abs(cite - quote_start), abs(cite - quote_end))
    def is_closest_cite(cite, quote_start, quote_end, next_cite):
        dis = find_dis(cite, quote_start, quote_end)
        next_dis = find_dis(next_cite, quote_start, quote_end)
        return dis < next_dis
    while j < len(cites_indices):
        if i >= len(quotes_idx):
            return found_pairs
        quote_start = quotes_idx[i][0]
        quote_end = quotes_idx[i][1]
        cite_idx = cites_indices[j]
        cite = cites[j]
        dis = find_dis(cite_idx, quote_start, quote_end)
        closest_cite = is_closest_cite(
            cite_idx, quote_start, quote_end, cites_indices[min(j+1, len(cites_indices)-1)]
        )
        if closest_cite and dis > window: i += 1
        elif closest_cite:
            if cite in found_pairs:
                found_pairs[cite].append((text[quote_start:quote_end], dis))
            else:
                found_pairs[cite] = [(text[quote_start:quote_end], dis)]
            i += 1
            if text[quote_end-1] == ',':
                if i < len(quotes_idx)-1:
                    next_quote_start = quotes_idx[i+1][0]
                    next_quote_end = quotes_idx[i+1][1]
                    dis = find_dis(cite_idx, next_quote_start, next_quote_end)
                    found_pairs[cite].append((text[next_quote_start:next_quote_end], dis))
                    j += 1; i += 1
            else:
                j += 1
        else:
            j += 1
    found_pairs = {k: [x for x in v if x[1] <= small_window] for k, v in found_pairs.items()}
    found_pairs = {k: v for k, v in found_pairs.items() if len(v) > 0}
    return found_pairs



def build_queries(
    cites_path="cites2did.pkl",
    case_path="case.law.citations.tsv",
    save_path=None,
    keep_citation=False,
    n=None,
    window_size=150
):
    # NOTE: This line is fixed to read the correct columns
    df = pd.read_csv(case_path, sep='\t', header=None, names=['doc_id', 'text', 'citations'])
    texts = df['text'].astype(str).apply(lambda t: t.replace('\n', ' ')).tolist()
    texts = [str(t).replace("\n", " ") for t in texts]
    print(f"Read tsv, sample text: {texts[0][:200]}")
    with open(cites_path, 'rb') as f:
        d = pickle.load(f)
    d = dict(d)
    citation_names = list(d.keys())
    name_list = [clean_cstr(n) for n in citation_names]
    random.shuffle(texts)
    if n is not None:
        texts = texts[:n]
    total_queries = []
    total_ans_ids = []
    total_citations = []
    total_direct_quotes = []
    qids = []
    for text in tqdm(texts):
        queries, ans_ids, citations, direct_quotes = build_queries_one_case(
            text, name_list, citation_names, d, keep_citation=keep_citation, window_size=window_size
        )
        if len(queries) == 0: continue
        total_queries.extend(queries)
        total_ans_ids.extend(ans_ids)
        total_citations.extend(citations)
        total_direct_quotes.extend(direct_quotes)
    qids = list(range(len(total_queries)))
    data = {
        'qid': qids,
        'text': total_queries,
        'ans': total_ans_ids,
        'citations': total_citations,
        'dq': total_direct_quotes,
    }
    pd.DataFrame(data=data).to_csv(
        save_path if save_path else "queries.tsv", sep='\t', header=False, index=False
    )

def build_query(label, text, keep_citation=True, window_size=150):
    idx = text.find(label)
    print(f"[DEBUG] Searching for label: {label}")
    if idx == -1:
        print(f"[DEBUG] Label not found as substring in text")
        norm_label = ' '.join(label.lower().split())
        norm_text = ' '.join(text.lower().split())
        idx = norm_text.find(norm_label)
        if idx == -1:
            print(f"[DEBUG] Label also NOT found in normalized text: {norm_label}")
            return -1
        else:
            print(f"[DEBUG] Label found in normalized text! Char index: {idx}")
            text = norm_text
    else:
        print(f"[DEBUG] Label found as substring! Char index: {idx}")
    words = text.split()
    char_positions = []
    curr_pos = 0
    for w in words:
        char_positions.append(curr_pos)
        curr_pos += len(w) + 1
    label_start_word = 0
    for i, pos in enumerate(char_positions):
        if pos >= idx:
            label_start_word = i
            break
    start = max(0, label_start_word - window_size)
    end = min(len(words), label_start_word + window_size)
    sentence = words[start:end]
    print(f"[DEBUG] Query window: {' '.join(sentence[:20])} ...")
    return " ".join(sentence)

def clean_query(query, case_labels):
    for c in case_labels:
        query = query.replace(c, " ")
    query = " ".join(query.split())
    return query

def build_queries_one_case(text, name_list, citation_names, d, keep_citation=False, window_size=150):
    try:
        case_labels, case_pos = extract_citations(text)
    except Exception:
        return -1, -1, [], []
    
    found_pairs = extract_dq_from_doc(text, case_labels, window=300, small_window=150)
    clean_case_labels = [clean_cstr(l) for l in case_labels]
    unique_ids = set()
    queries, ans_ids, citations, direct_quotes = [], [], [], []
    
    for i in range(len(clean_case_labels)):
        l = clean_case_labels[i]
        if not (l in name_list):
            continue
        match_id = name_list.index(l)
        match = citation_names[match_id]
        if d[match] not in unique_ids:
            uc = case_labels[i]
            ucid = d[match]
            unique_ids.add(ucid)
            query = build_query(uc, text, keep_citation=keep_citation, window_size=window_size)
            if query == -1:
                continue
            queries.append(query)
            ans_ids.append(ucid)
            citations.append(uc)
            
            # FIX: Handle None case for found_pairs
            if found_pairs is not None and uc in found_pairs:
                direct_quotes.append(found_pairs[uc])
            else:
                direct_quotes.append(None)
    
    return queries, ans_ids, citations, direct_quotes
