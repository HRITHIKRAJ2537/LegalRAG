import os
import lzma

in_folder = r"Indian/archive/processed_batches/Kaggle-data"
out_folder = r"Indian/archive/processed_batches"

# create output folder if needed
os.makedirs(out_folder, exist_ok=True)

for filename in os.listdir(in_folder):
    in_path = os.path.join(in_folder, filename)
    if not os.path.isfile(in_path):
        continue  # skip subfolders

    out_path = os.path.join(out_folder, f"{filename}.xz")

    with open(in_path, "rb") as fin, lzma.open(out_path, "wb", preset=6) as fout:
        fout.write(fin.read())

    print("✅ Compressed:", out_path)
