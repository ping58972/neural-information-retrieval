"""Build and query FAISS indexes, with a BM25 baseline."""
from collections import Counter
from math import log1p

import faiss

from inventory import tokenize


def build_indexes(vectors, nlist=8):
    if not 1 <= nlist <= len(vectors):
        raise ValueError("nlist must fit the vector collection")
    faiss.omp_set_num_threads(1)
    dimension = vectors.shape[1]
    exact = faiss.IndexFlatIP(dimension)
    exact.add(vectors)
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed = 41
    ivf.train(vectors)
    ivf.add(vectors)
    return exact, ivf


class BM25:
    def __init__(self, documents):
        self.docs = [Counter(tokenize(text)) for text in documents]
        self.lengths = [doc.total() for doc in self.docs]
        self.average = sum(self.lengths) / len(self.lengths) or 1
        self.frequency = Counter(term for doc in self.docs for term in doc)

    def search(self, query, k):
        terms = set(tokenize(query))
        scores = []
        for index, (counts, length) in enumerate(zip(self.docs, self.lengths, strict=True)):
            normalizer = 1.2 * (0.25 + 0.75 * length / self.average)
            score = sum(log1p((len(self.docs) - self.frequency[term] + 0.5) /
                              (self.frequency[term] + 0.5))
                        * 2.2 * counts[term] / (counts[term] + normalizer) for term in terms)
            if score:
                scores.append((-score, index))
        return [index for _, index in sorted(scores)[:k]]
