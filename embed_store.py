import chromadb
from sentence_transformers import SentenceTransformer
from chunker import chunk_all
model=SentenceTransformer("all-MiniLM-L6-v2")
def build_database(folder="requests/src"):
    chunks=chunk_all(folder)
    print("chunks to store:",len(chunks))
    texts_to_embed=[
        f"{c['name']}({c['path']})\n{c['text']}" for c in chunks

    ]
    print("creating embeddings...")
    embeddings=model.encode(texts_to_embed,show_progress_bar=True).tolist()
    client=chromadb.PersistentClient(path="chroma_db")
    try:
        client.delete_collection("code_chunks")
    except Exception:
        pass
    collection=client.create_collection(
        name="code_chunks",
        metadata={"hnsw:space":"cosine"},
    )
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "path": c["path"].replace("\\","/"),
                "name": c["name"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
            }
            for c in chunks
        ],
    )
    print("stored in database:",collection.count())
if __name__=="__main__":
    build_database()