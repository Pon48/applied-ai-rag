import fitz  # PyMuPDF
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. EXTRACT TEXT + CONVERT TABLES TO MARKDOWN..when an LLM reads 
# | DPDP Act | Digital Personal Data Protection Act |  (markdown tables), 
# it understands row-and-column relationships far better than flattened lines of text.
def load_pdf_with_tables(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages = []
    
    for page_num, page in enumerate(doc, start=1):
        # Detect bordered tables on the page
        tables = page.find_tables()
        
        if tables.tables:
            # Extract non-table text + append each detected table as clean Markdown
            # (clip out table bounding boxes so we don't duplicate table text!)
            table_rects = [fitz.Rect(t.bbox) for t in tables.tables]
            blocks = page.get_text("blocks")
            non_table_text = []
            
            for b in blocks:
                block_rect = fitz.Rect(b[:4])
                # Keep text block only if it does NOT overlap with any table box
                if not any(block_rect.intersects(tr) for tr in table_rects):
                    non_table_text.append(b[4].strip())
                    
            markdown_tables = [t.to_markdown() for t in tables.tables]
            combined_text = "\n\n".join(non_table_text + markdown_tables).strip()
        else:
            combined_text = page.get_text("text").strip()
            
        if combined_text:
            pages.append({
                "page_number": page_num,
                "source": pdf_path,
                "has_table": bool(tables.tables),
                "text": combined_text
            })
            
    print(f"Loaded {len(pages)} non-empty pages from '{pdf_path}'.")
    return pages

# 2. TOKEN COUNTER
encoder = tiktoken.get_encoding("cl100k_base")
def count_tokens(text: str) -> int:
    return len(encoder.encode(text))

# 3. RECURSIVE TOKEN-AWARE CHUNKING
def create_chunks(pages: list[dict], chunk_size_tokens: int = 300, overlap_tokens: int = 50) -> list[dict]:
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
                "has_table": page["has_table"],
                "source": page["source"],
                "token_count": count_tokens(chunk_text),
                "text": chunk_text
            })
            
    return all_chunks

if __name__ == "__main__":
    pages = load_pdf_with_tables("data/rbi_free_ai_report.pdf")
    chunks = create_chunks(pages, chunk_size_tokens=300, overlap_tokens=50)
    
    print(f"Total chunks created: {len(chunks)}\n")
    
    # Inspect Page 5 (List of Abbreviations) to verify clean Markdown table output!
    print("=== PAGE 5 WITH MARKDOWN TABLE EXTRACTION ===")
    for c in [ch for ch in chunks if ch["page_number"] == 5]:
        print(f"[{c['chunk_id']} | {c['token_count']} tokens]")
        print(c["text"])
        print("-" * 60)
