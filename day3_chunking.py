import fitz  # PyMuPDF: fast, reliable library for reading PDF text
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. EXTRACT TEXT PAGE-BY-PAGE (Keeping page numbers for citations later)
def load_pdf_with_metadata(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages = []
    
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:  # Skip completely blank pages
            pages.append({
                "page_number": page_num,
                "source": pdf_path,
                "text": text
            })
            
    print(f"Loaded {len(pages)} non-empty pages from '{pdf_path}'.")
    return pages

# 2. TOKEN COUNTER (Applying Day 1's lesson: always measure in tokens, not words)
encoder = tiktoken.get_encoding("cl100k_base")
def count_tokens(text: str) -> int:
    return len(encoder.encode(text))

# 3. RECURSIVE TOKEN-AWARE CHUNKING
def create_chunks(pages: list[dict], chunk_size_tokens: int = 300, overlap_tokens: int = 50) -> list[dict]:
    # Tries to split at paragraphs (\n\n) first, then lines (\n), then sentences (. )
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size_tokens,
        chunk_overlap=overlap_tokens,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    all_chunks = []
    for page in pages:
        page_chunks = splitter.split_text(page["text"])
        for idx, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "chunk_id": f"p{page['page_number']}_c{idx}",
                "page_number": page["page_number"],
                "source": page["source"],
                "token_count": count_tokens(chunk_text),
                "text": chunk_text
            })
            
    return all_chunks

if __name__ == "__main__":
    # Load and chunk your PDF
    pages = load_pdf_with_metadata("data/rbi_free_ai_report.pdf")
    chunks = create_chunks(pages, chunk_size_tokens=300, overlap_tokens=50)
    
    print(f"Total chunks created: {len(chunks)}\n")
    
    # Inspect the first 3 chunks to verify clean boundaries and token counts
    for chunk in chunks[:3]:
        print(f"--- {chunk['chunk_id']} | Page {chunk['page_number']} | {chunk['token_count']} tokens ---")
        print(chunk["text"][:250] + "...\n")
