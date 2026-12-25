import chromadb
from chromadb.utils import embedding_functions
# Reuse your Day 3 PDF loader and token-aware chunker directly!
from day3_chunking import load_pdf_with_tables, create_chunks

# 1. Initialize a PERSISTENT ChromaDB on disk (saves to ./chroma_db folder)
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# 2. Configure the exact same open-source embedding model from Day 2
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# 3. Create (or load if already created) a collection using Cosine Similarity
collection = chroma_client.get_or_create_collection(
    name="rbi_free_ai_report",
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"}  # Explicitly use cosine similarity!
)

def build_vector_index(pdf_path: str):
    # Only embed and insert if the collection is currently empty
    if collection.count() > 0:
        print(f"Collection already contains {collection.count()} chunks. Skipping re-indexing.")
        return

    print("Chunking PDF and generating embeddings (this takes ~10-20 seconds once)...")
    pages = load_pdf_with_tables(pdf_path)
    chunks = create_chunks(pages, chunk_size_tokens=300, overlap_tokens=50)

    # Prepare parallel lists required by ChromaDB
    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "page_number": c["page_number"],
            "has_table": c["has_table"],
            "token_count": c["token_count"]
        }
        for c in chunks
    ]

    # Add everything to ChromaDB in one batch
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"Successfully indexed {collection.count()} chunks into ChromaDB!\n")

def query_report(question: str, top_k: int = 3, where_filter: dict = None):
    print(f"Question: '{question}'")
    if where_filter:
        print(f"Active Metadata Filter: {where_filter}")

    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        where=where_filter  # Optional metadata filter!
    )

    # Unpack ChromaDB's nested list response
    for rank in range(len(results["ids"][0])):
        chunk_id = results["ids"][0][rank]
        distance = results["distances"][0][rank]
        # Chroma returns cosine DISTANCE (0 = identical); convert to similarity (1 - distance)
        similarity = 1 - distance
        meta = results["metadatas"][0][rank]
        text_preview = results["documents"][0][rank].replace("\n", " ")[:180]

        print(f"  {rank+1}. [Sim: {similarity:.4f} | Page {meta['page_number']} | Table: {meta['has_table']}]")
        print(f"     {text_preview}...")
    print("-" * 70)

if __name__ == "__main__":
    # Step A: Index the RBI report (runs once, then loads instantly on future runs)
    build_vector_index("data/rbi_free_ai_report.pdf")

    # Step B: Test standard semantic queries on your RBI report
    query_report("What are the 7 Sutras in the FREE-AI framework?")
    query_report("What does the report recommend about Red Teaming AI models?")

    # Step C: Test Metadata Filtering (search ONLY chunks that contain tables!)
    query_report(
        "What does DPDP Act stand for?",
        top_k=2,
        where_filter={"has_table": True}
    )
