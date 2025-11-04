import duckdb
import time

tsv_gz = "collection/collection.passage.tsv.gz"   # check spelling: "collection" vs "collections"
db_path = "passages.duckdb"

print(f"🔄 Connecting to DuckDB at {db_path}...")
con = duckdb.connect(db_path)

print("🔄 Creating table schema (pid INTEGER, text STRING)...")
con.execute("CREATE TABLE IF NOT EXISTS passages (pid INTEGER, text STRING)")

print("📊 Counting existing rows before import...")
before_count = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
print(f"   Existing passages: {before_count:,}")

print(f"🔄 Starting COPY from {tsv_gz}...")
start = time.time()

# ✅ Correct DuckDB COPY
con.execute(f"""
    COPY passages
    FROM '{tsv_gz}'
    (DELIMITER '\t');
""")

end = time.time()
print(f"✅ COPY finished in {end - start:.2f} seconds")

print("📊 Counting rows after import...")
after_count = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
print(f"   Total passages now: {after_count:,}")
print(f"   Newly inserted: {after_count - before_count:,}")

print("🔄 Creating index on pid...")
con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_pid ON passages(pid)")

print("📊 Verifying index works (fetch 3 random rows)...")
sample = con.execute("SELECT * FROM passages USING SAMPLE 3").fetchall()
for pid, text in sample:
    print(f"   pid={pid} text[:50]={text[:50]!r}")

con.commit()
con.close()

print(f"✅ DuckDB created at {db_path}")