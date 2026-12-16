import chunker
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
tok = model.tokenizer
limit = model.max_seq_length


def report(label, max_chars):
    chunker.MAX_CHUNK_CHARS = max_chars
    chunks = chunker.chunk_all("requests/src")
    counts = [
        len(tok(f"{c['name']} ({c['path']})\n{c['text']}")["input_ids"])
        for c in chunks
    ]
    too_long = sum(n > limit for n in counts)
    print(f"{label}: {len(chunks)} chunks, {too_long} longer than {limit} tokens, "
          f"longest = {max(counts)} tokens")


report("No splitting", None)
report("Split at 800 characters", 800)