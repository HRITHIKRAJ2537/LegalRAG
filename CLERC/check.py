import pandas as pd

df = pd.read_csv("Indian/archive/processed_output/collection.majority_only=True.tsv", sep='\t', names=['doc_id', 'text'])
print(df.head(10))  # print first 10 rows
from retrieval.src.load_queries import build_query  # or paste the function inline

sample_text = df.iloc[0, 1]
sample_label = "Dwivedi v. Union"  # or any citation you see in that doc
print(build_query(sample_label, sample_text, keep_citation=True, window_size=150)[:500])
