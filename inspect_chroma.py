import chromadb

CHROMA_PATH = "data/chroma_db"

client = chromadb.PersistentClient(path=CHROMA_PATH)

print("\n========== CHROMA DATABASE ==========")
print("Database path:", CHROMA_PATH)

collections = client.list_collections()

print("\nTotal collections:", len(collections))

for collection in collections:
    print("\n--------------------------------")
    print("Collection:", collection.name)
    print("Total records:", collection.count())

    records = collection.peek(limit=5)

    print("\nStored IDs:")
    print(records.get("ids"))

    print("\nStored Documents:")
    print(records.get("documents"))

    print("\nStored Metadata:")
    print(records.get("metadatas"))