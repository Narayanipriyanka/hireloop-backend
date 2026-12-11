from config.settings import settings
import chromadb

DB_PATH = settings.chroma_db_dir
COLLECTION_NAME = "resume_chunks"

print("\n========== CHROMA DATABASE INSPECTION ==========")
print(f"Database path: {DB_PATH}")

client = chromadb.PersistentClient(path=str(DB_PATH))
collections = client.list_collections()

print(f"\nTotal collections: {len(collections)}")

for item in collections:
    print("Collection:", item.name)

names = [item.name for item in collections]

if COLLECTION_NAME not in names:
    print(f"\nCollection '{COLLECTION_NAME}' not found.")
    raise SystemExit(0)

collection = client.get_collection(name=COLLECTION_NAME)

print(f"\nCollection name: {COLLECTION_NAME}")
print(f"Total stored chunks: {collection.count()}")

if collection.count() == 0:
    print("Collection is empty.")
    raise SystemExit(0)

records = collection.get(
    limit=5,
    include=["documents", "metadatas", "embeddings"]
)

print("\n========== SAMPLE RECORDS ==========")

for i, record_id in enumerate(records["ids"]):
    print(f"\nRecord {i + 1}")
    print("Chunk ID:", record_id)

    metadata = records["metadatas"][i] or {}
    print("Candidate ID:", metadata.get("candidate_id"))
    print("Filename:", metadata.get("source_filename"))
    print("Page:", metadata.get("page_number"))
    print("Chunk index:", metadata.get("chunk_index"))

    document = records["documents"][i] or ""
    print("Stored text:", document[:500])

    embedding = records["embeddings"][i]
    if embedding is not None:
        print("Embedding dimensions:", len(embedding))
        print("Embedding sample:", embedding[:5])

print("\n========== INSPECTION COMPLETED ==========")
