import numpy as np
from rank_bm25 import BM25Okapi

from chunker import chunk_document
from retriever import get_model
from textutils import tokenize


class DocIndex:
    def __init__(self, files):
        # files = list of (file name, text)
        self.chunks = []
        for path, content in files:
            content = content.replace("\r\n", "\n")
            self.chunks.extend(chunk_document(path, content))

        if not self.chunks:
            raise ValueError("No readable text was found in the uploaded files.")

        texts = [f"{c['name']} {c['path']} {c['text']}" for c in self.chunks]
        self.embeddings = get_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def _vector_ids(self, question, n):
        q = get_model().encode([question], normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        return [int(i) for i in np.argsort(-scores)[:n]]

    def _keyword_ids(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        return [int(i) for i in np.argsort(-scores)[:n]]

    def search(self, question, method="hybrid", top_k=5, pool=20):
        if method == "vector":
            ids = self._vector_ids(question, top_k)
        elif method == "keyword":
            ids = self._keyword_ids(question, top_k)
        else:
            points = {}
            for id_list, weight in ((self._vector_ids(question, pool), 3),
                                    (self._keyword_ids(question, pool), 1)):
                for rank, i in enumerate(id_list):
                    points[i] = points.get(i, 0) + weight / (60 + rank + 1)
            ids = sorted(points, key=points.get, reverse=True)[:top_k]

        return [self.chunks[i] for i in ids]