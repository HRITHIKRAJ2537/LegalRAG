import lzma
import json
import sys
from tqdm import tqdm, trange
import pandas as pd
from nltk.tokenize import sent_tokenize, word_tokenize
from eyecite import get_citations, clean_text, resolve_citations, annotate_citations
from eyecite.models import FullCaseCitation, Resource, CaseCitation
from eyecite.resolve import resolve_full_citation
from eyecite.tokenizers import HyperscanTokenizer
import re
ENDPUNCTS = ['.','!', ')', '"', '?']

def read_trec(path):
    with open(path, "r") as f:
        lines = f.readlines()
        f.close()
    trec = {}
    for line in lines:
        qid, _, pid, _, score, _ = line.strip().split(" ")
        if qid not in trec:
            trec[qid] = [(pid, score)]
        else:
            trec[qid].append((pid, score))
    return trec


def take_max_k(path, k):
    with open(path, "r") as f:
        lines = f.readlines()
        f.close()
    path = path.replace(".tsv", f"_{k}.tsv")
    with open(path, "w") as f:
        for line in lines[:k]:
            f.write(line)
        f.close()

def read_qrels_doc(path):
    qrels = {}
    with open(path, "r") as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='Reading qrels', total=len(lines)):
            qid, _, did, _ = line.strip().split()
            qrels[qid] = did
    return qrels

def read_mapping(path):
    mapping = {}
    with open(path, "r") as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='Reading mapping', total=len(lines)):
            pid, did = line.strip().split()
            mapping[pid] = did
    return mapping

def read_qrels_passage(path):
    qrels = {}
    with open(path, "r") as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='Reading qrels', total=len(lines)):
            qid, _, pid, _ = line.strip().split()
            if qid not in qrels:
                qrels[qid] = set([pid])
            else:
                qrels[qid].add(pid)
    return qrels

def read_did2pid(path):
    did2pid = {}
    with open(path, "r") as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='Reading did2pid', total=len(lines)):
            did, pids = line.split("\t")
            pids = pids.strip().strip('][').split(', ')
            did2pid[did] = pids
    return did2pid

# speed read tsv file line by line
def sread_tsv(path, k=None):
    collections = []
    pids = []
    with open(path) as f:
        i = 0
        for line in f:
            pid, text, *rest = line.strip().split("\t")
            collections.append(text)
            pids.append(pid)
            i += 1
            if i % 1000000 == 0:
                print(f'Loaded {(i // 1000 // 1000) }M', end='\n', flush=True)
            if k != None and i == k:
                break
        f.close()
    return pids, collections

def clean_cstr(c):
    # remove spaces and dots
    l = re.sub(r'\W+', '', c)
    return l

def read_tsv(path, names=None):
    if names == None:
        if 'passages' in path:
            names = ['pid', 'text']
        elif 'queries' in path:
            names = ['qid', 'text', 'ans_id']
        else:
            raise NotImplementedError("neither passages nor queries")
    df = pd.read_csv(path, sep='\t', names=names)
    return df

def build_collection():
    with lzma.open("data/data.jsonl.xz") as f:
        case_ids, case_bodies, citations = [], [], []
        for line in tqdm(f):
            case = json.loads(str(line, 'utf8'))
            case_ids.append(case['id'])
            body = []
            for item in case['casebody']['data']['opinions']:
                body.append(item['text'])
            cites = []
            case_bodies.append(" ".join(body))
            with open('temp.txt', 'w') as sys.stdout:
                print(f"case: {case}")
            for c in case['citations']:
                cites.append(c['cite'])
                if c['type'] == 'official' and len(cites) > 1:
                    # swap the official to the first entry
                    cites[0], cites[-1] = cites[-1], cites[0]
            citations.append(cites)
            break
    return case_ids, case_bodies, citations

def clean_paragraph(text):
    sents = sent_tokenize(text)
    new_text = []
    if sents[0].isupper():
        new_text.append(sents[0])
    if len(sents) > 1:
        new_text.append(" ".join(sents[1:-1]))
    if sents[-1][-1] in ENDPUNCTS:
        new_text.append(sents[-1])
    return " ".join(new_text)

def match_by_token_overlap(case_name, name_list):
    for i in range(len(name_list)):
        name = name_list[i]
        if name != case_name:
            continue
        else:
            return i
    return -1


WS = r'[ \t\xa0\u00a0]+'  # typical spaces incl. non-breaking
# Build versatile vs pattern: v, vs, Vs, V., Versus etc.
VS = r'(?:v|vs|vs\.|v\.|V\.|Vs\.|VS\.|Versus)'
def normalize_text(t: str) -> str:
    # unify whitespace
    t = t.replace('\r', '\n')
    t = re.sub(r'[ \t\u00a0]+', ' ', t)
    t = re.sub(r'\n+', '\n', t)
    return t

def extract_citations(text):
    text = normalize_text(str(text))

    citations = []
    positions = []

    party_block_patterns = [
        # PETITIONER/RESPONDENT blocks
        r'PETITIONER:\s*(.+)',
        r'RESPONDENT:\s*(.+)',
        # A single summary line with Vs.
        rf'([A-Z][\w .,&()/-]+){WS}{VS}{WS}([A-Z][\w .,&()/-]+)'
    ]

    # Collect party-based names
    party_names = set()
    for p in party_block_patterns:
        for m in re.finditer(p, text, flags=re.I):
            if m.lastindex and m.lastindex >= 2:
                left = m.group(1).strip()
                right = m.group(2).strip()
                party_names.add(f"{left} v. {right}")
            elif m.lastindex == 1:
                val = m.group(1).strip()
                # sometimes lines like "NEPTUNE ASSURANCE CO. LTD. & ORS."
                # keep as candidate; combine later if both sides found
                party_names.add(val)

    # Heuristic: if two strong party lines found near each other, combine
    lines = text.split('\n')
    caps_lines = [ln.strip() for ln in lines if len(ln.strip()) > 0 and ln.strip().upper() == ln.strip()]
    if len(caps_lines) >= 2:
        party_names.add(f"{caps_lines[0].title()} v. {caps_lines[1].title()}")

    # Reporter citation patterns (very loose)
    reporter_patterns = [
        r'\b(\d{4}\s*AIR\s*\d+(?:\s*\([^)]+\))?)\b',
        r'\b(\d{4}\s*SCC\s*\(?\d+\)?\s*\d*)\b',
        r'\b(\d{4}\s*SCR\s*\(?\d+\)?\s*\d*)\b',
        r'\b((?:\d{4}|\(\d{4}\))\s*[A-Z]{2,}\s*\d+(?:\s*\([^)]+\))?)\b',
    ]

    # Compile party “vs” pattern broadly
    vs_pattern = re.compile(rf'([A-Z][\w .,&()/-]+?){WS}{VS}{WS}([A-Z][\w .,&()/-]+?)' r'(?=[,.;:\n]|$)', re.I)
    for m in vs_pattern.finditer(text):
        full = f"{m.group(1).strip()} v. {m.group(2).strip()}"
        citations.append(full)
        positions.append((m.start(1), m.end(2)))

    # Add party_names into citations (without positions)
    for nm in party_names:
        if nm and nm not in citations:
            citations.append(nm)

    # Reporter matches with positions
    for p in reporter_patterns:
        for m in re.finditer(p, text, flags=re.I):
            val = m.group(1).strip()
            citations.append(val)
            positions.append((m.start(1), m.end(1)))

    # Dedup while preserving order
    seen = set()
    unique_cites = []
    for c in citations:
        if c not in seen:
            unique_cites.append(c)
            seen.add(c)

    # If still empty, try super-loose uppercase header heuristic
    if not unique_cites:
        # Try to find a header line containing Vs
        header = None
        for ln in lines[:40]:
            if re.search(rf'\b{VS}\b', ln, re.I) and len(ln.split()) <= 30:
                header = ln.strip()
                break
        if header:
            header = re.sub(rf'\b{VS}\b', 'v.', header, flags=re.I)
            unique_cites.append(header)

    # Convert positions default if not tracked for some party_names
    pos = positions if positions else [(0, 0)] * len(unique_cites)
    return unique_cites, pos[:len(unique_cites)]

if __name__ == "__main__":
    func = sys.argv[1]
    if func == 'take_max_k':
        path = sys.argv[2]
        k = int(sys.argv[3])
        take_max_k(path, k)