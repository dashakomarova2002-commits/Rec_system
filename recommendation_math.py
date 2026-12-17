"""Explicit TF-IDF and cosine formulas used by the course project.

NumPy supplies arrays; no ready-made ranking model is used.
"""
import math
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, issparse


def cosine_similarity(left, right=None):
    """cos(x,y) = sum(x_i*y_i) / (sqrt(sum(x_i²))*sqrt(sum(y_i²))).

    A zero vector has similarity zero to every vector, including itself.
    Signed preference vectors therefore produce values in [-1, 1].
    """
    # Keep preference rows sparse. Only the pairwise result is dense.
    sparse = issparse(left) or issparse(right)
    def prepare(values):
        return csr_matrix(values, dtype=float) if sparse else np.asarray(values, dtype=float)

    def norms(values):
        if sparse:
            return np.sqrt(np.asarray(values.multiply(values).sum(axis=1)).ravel())
        return np.sqrt(np.sum(values * values, axis=1))

    left = prepare(left)
    right = left if right is None else prepare(right)
    numerator = left @ right.T
    if sparse:
        numerator = numerator.toarray()
    left_norm = norms(left)
    right_norm = left_norm if right is left else norms(right)
    denominator = left_norm[:, None] * right_norm[None, :]
    result = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return np.clip(result, -1.0, 1.0)


class TfidfEncoder:
    """Unigrams + bigrams; logarithmic TF, smoothed IDF, L2 normalization.

    tf = 1 + ln(count); idf = 1 + ln((N+1)/(df+1)); w = tf * idf.
    The vocabulary is fitted on catalogue texts, then reused for profiles.
    """

    @staticmethod
    def _terms(text):
        tokens = re.findall(r"(?u)\b\w+\b", str(text).lower())
        return tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])]

    def fit(self, documents):
        counts = Counter()
        documents = list(documents)
        for document in documents:
            counts.update(set(self._terms(document)))
        self.vocabulary = {term: index for index, term in enumerate(sorted(counts))}
        self.idf = {term: 1.0 + math.log((len(documents) + 1) / (df + 1))
                    for term, df in counts.items()}
        return self

    def transform(self, documents):
        documents = list(documents)
        matrix = np.zeros((len(documents), len(self.vocabulary)), dtype=float)
        for row, document in enumerate(documents):
            weights = [(self.vocabulary[term], (1.0 + math.log(count)) * self.idf[term])
                       for term, count in Counter(self._terms(document)).items()
                       if term in self.vocabulary]
            norm = math.sqrt(sum(weight * weight for _, weight in weights))
            for column, weight in weights:
                matrix[row, column] = weight / norm
        return matrix

