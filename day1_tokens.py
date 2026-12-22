import tiktoken

# Load a standard tokenizer to inspect how text splits into tokens
encoder = tiktoken.get_encoding("cl100k_base")

samples = [
    "Data Science is fun.",
    "EBITDA margin contracted by 145 bps YoY in Q3FY26.",
    "def calculate_cosine_similarity(vec_a, vec_b):"
]

for text in samples:
    tokens = encoder.encode(text)
    decoded_pieces = [encoder.decode([t]) for t in tokens]
    print(f"Text: {text}")
    print(f"Token Count: {len(tokens)} | Pieces: {decoded_pieces}\n")
