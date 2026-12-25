import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load a fast, industry-standard embedding model (outputs 384 numbers per sentence). In other words, it can convert each sentence into a 384 numbered vector.
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Sample enterprise knowledge base
documents = [
    "Home loan borrowers on floating interest rates incur zero prepayment penalties.",
    "Credit card late payment fees apply if the minimum due is not cleared by the due date.",
    "Employees are entitled to 24 days of paid annual leave per calendar year.",
    "To reset your corporate VPN password, submit a ticket on the IT service portal.",
    "Fixed deposit premature withdrawals attract a 1% interest rate reduction."
]

# Convert all 5 documents into a 2D NumPy array of shape (5, 384)
doc_embeddings = model.encode(documents)
print(f"Embedding matrix shape: {doc_embeddings.shape}\n")

# 3. Write Cosine Similarity from scratch using NumPy
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return float(dot_product / (norm_a * norm_b))

# 4. Semantic search function
def search(query: str, top_k: int = 2):
    query_embedding = model.encode(query)
    
    scored_docs = []
    for doc, doc_vec in zip(documents, doc_embeddings):
        score = cosine_similarity(query_embedding, doc_vec)
        scored_docs.append((score, doc))
    
    # Sort highest similarity score first
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    print(f"Query: '{query}'")
    for rank, (score, doc) in enumerate(scored_docs[:top_k], 1):
        print(f"  {rank}. [Score: {score:.4f}] {doc}")
    print("-" * 60)

# Test queries (Notice: queries use completely different words from the documents!)
search("Can I close my housing loan early without paying extra charges?")
search("How many vacation days do staff get?")
search("What happens if I break my Fixed Deposit  before maturity?")
