import math
import re
from collections import Counter

import numpy as np


def tokenize(text):
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


class DenseRetriever:
    def __init__(self, chunks, embeddings, embedder):
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.embedder = embedder

    def search(self, query, top_k=4):
        query_vector = self.embedder.encode_query(query)
        scores = self.embeddings @ query_vector
        order = sorted(
            range(len(self.chunks)),
            key=lambda index: (-float(scores[index]), self.chunks[index]["chunk_id"]),
        )[:top_k]
        return [
            {**self.chunks[index], "score": float(scores[index])} for index in order
        ]


class TfidfRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        documents = [
            tokenize(f"{chunk['source_title']} {chunk['section']} {chunk['text']}")
            for chunk in chunks
        ]
        document_frequency = Counter()
        for tokens in documents:
            document_frequency.update(set(tokens))
        total = len(documents)
        self.idf = {
            term: math.log((1 + total) / (1 + count)) + 1.0
            for term, count in document_frequency.items()
        }
        self.vectors = [self._vectorize(tokens) for tokens in documents]

    def _vectorize(self, tokens):
        counts = Counter(tokens)
        vector = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def search(self, query, top_k=4):
        query_vector = self._vectorize(tokenize(query))
        scores = []
        for index, vector in enumerate(self.vectors):
            score = sum(
                value * vector.get(term, 0.0)
                for term, value in query_vector.items()
            )
            scores.append((score, index))
        scores.sort(key=lambda item: (-item[0], self.chunks[item[1]]["chunk_id"]))
        return [
            {**self.chunks[index], "score": float(score)}
            for score, index in scores[:top_k]
        ]


def has_sufficient_evidence(results, threshold):
    return bool(results) and results[0]["score"] >= threshold
