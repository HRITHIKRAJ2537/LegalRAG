import pandas as pd, pickle, random
from data_utils import extract_citations, clean_cstr

tsv = r"Indian/archive/processed_output/collection.majority_only=True.tsv"
pkl = r"Indian/archive/processed_output/cites2did.pkl"



df = pd.read_csv(tsv, sep='\t', header=None, names=['did','text','citations'], quoting=3, on_bad_lines='skip')
with open(pkl, 'rb') as f:
    d = dict(pickle.load(f))

name_list = set(clean_cstr(k) for k in d.keys())

sample_texts = df['text'].dropna().sample(10, random_state=0).tolist()

for idx, t in enumerate(sample_texts, 1):
    t = str(t).replace('\n',' ')
    labels, pos = extract_citations(t)
    cleaned = [clean_cstr(x) for x in labels]
    overlap = [x for x in cleaned if x in name_list]
    print(f"[{idx}] labels found={len(labels)}, overlap with map={len(overlap)}")
    if idx <= 2:
        print("example labels:", labels[:10])
        print("example cleaned:", cleaned[:10])
        print("overlap:", overlap[:10])
