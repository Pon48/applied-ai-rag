import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
# Reuse your Day 4 persistent ChromaDB collection directly!
from day4_vectordb import collection, build_vector_index

load_dotenv()
client = genai.Client()

# 1. RETRIEVE: Fetch top-k relevant chunks + their page numbers from ChromaDB
def retrieve_context(question: str, top_k: int = 4, where_filter: dict = None) -> tuple[str, list[int]]:
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        where=where_filter
    )
    
    context_blocks = []
    source_pages = []
    
    for rank in range(len(results["ids"][0])):
        doc_text = results["documents"][0][rank]
        page_num = results["metadatas"][0][rank]["page_number"]
        sim_score = 1 - results["distances"][0][rank]
        
        source_pages.append(page_num)
        # Label each chunk clearly with its page number so the LLM can cite it!
        context_blocks.append(f"[Source: Page {page_num} | Relevance: {sim_score:.2f}]\n{doc_text}")
        
    formatted_context = "\n\n---\n\n".join(context_blocks)
    return formatted_context, sorted(set(source_pages))

# 2. GENERATE: Ask Gemini to answer strictly using ONLY the retrieved context
def ask_rbi_rag(question: str, top_k: int = 4, where_filter: dict = None) -> dict:
    start_time = time.perf_counter()
    
    # Step A: Retrieve matching chunks
    context, pages = retrieve_context(question, top_k=top_k, where_filter=where_filter)
    
    # Step B: Build grounded prompt
    system_rules = (
        "You are an RBI Financial AI Compliance Assistant. "
        "Answer the user's question using ONLY the provided context excerpts from the RBI FREE-AI Committee Report. "
        "Cite the exact page numbers (e.g., [Page 47]) for every claim you make. "
        "If the context does not contain enough information to answer, strictly reply: "
        "'I cannot find this information in the provided RBI FREE-AI report.'"
    )
    
    user_payload = f"""Context Excerpts:
{context}

User Question: {question}
"""

    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]
    
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_payload,
                config=types.GenerateContentConfig(
                    system_instruction=system_rules,
                    temperature=0.0,  # Zero randomness for strict factual grounding
                ),
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            
            return {
                "question": question,
                "answer": response.text,
                "cited_pages_retrieved": pages,
                "model_used": model_name,
                "latency_ms": round(elapsed_ms),
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
            }
        except APIError as e:
            print(f"[{model_name} busy: {e.message} -> trying fallback...]")
            
    raise RuntimeError("All Gemini models are temporarily unavailable.")

if __name__ == "__main__":
    # Ensure index exists (skips instantly since your 228 chunks are already saved!)
    build_vector_index("data/rbi_free_ai_report.pdf")
    
    # Test 1: Multi-fact policy question
    res1 = ask_rbi_rag("What are the 7 Sutras in the RBI FREE-AI framework?")
    print(f"\nQ: {res1['question']}")
    print(f"A:\n{res1['answer']}")
    print(f"[Retrieved Pages: {res1['cited_pages_retrieved']} | Latency: {res1['latency_ms']}ms | Tokens: {res1['input_tokens']} in / {res1['output_tokens']} out]")
    print("=" * 75)

    # Test 2: Specific recommendation query
    res2 = ask_rbi_rag("What does Recommendation 20 say about Red Teaming frequency?")
    print(f"\nQ: {res2['question']}")
    print(f"A:\n{res2['answer']}")
    print(f"[Retrieved Pages: {res2['cited_pages_retrieved']} | Latency: {res2['latency_ms']}ms]")
    print("=" * 75)

    # Test 3: Hallucination / Out-of-Scope Guardrail Test (Must refuse to answer!)
    res3 = ask_rbi_rag("What is the current RBI repo rate for home loans in December 2026?")
    print(f"\nQ: {res3['question']}")
    print(f"A:\n{res3['answer']}")
    print(f"[Retrieved Pages: {res3['cited_pages_retrieved']} | Latency: {res3['latency_ms']}ms]")
    print("=" * 75)
