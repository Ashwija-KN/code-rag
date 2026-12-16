import os

import chromadb
from sentence_transformers import SentenceTransformer

_model = None
_collection = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def get_collection():
    global _collection
    if _collection is None:
        if not os.path.isdir("chroma_db"):
            raise FileNotFoundError("chroma_db not found. Run: python embed_store.py")
        client = chromadb.PersistentClient(path="chroma_db")
        _collection = client.get_collection("code_chunks")
    return _collection


def retrieve(question, top_k=5):
    question_embedding = get_model().encode([question]).tolist()

    results = get_collection().query(
        query_embeddings=question_embedding,
        n_results=top_k,
    )

    found = []
    for i in range(len(results["ids"][0])):
        found.append({
            "text": results["documents"][0][i],
            "path": results["metadatas"][0][i]["path"],
            "name": results["metadatas"][0][i]["name"],
            "start_line": results["metadatas"][0][i]["start_line"],
            "end_line": results["metadatas"][0][i]["end_line"],
            "score": round(1 - results["distances"][0][i], 3),
        })
    return found


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or type 'quit'): ")
        if question.strip().lower() == "quit":
            break

        for r in retrieve(question):
            print(f"\n{r['name']}  [{r['path']}:{r['start_line']}-{r['end_line']}]  score={r['score']}")
            print(r["text"][:150].replace("\n", " "))