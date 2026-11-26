"""BM25 con matrices ralas (rank_bm25 recorre todos los documentos en Python y no
escala a ~230 mil páginas).

Variante Lucene: idf = log(1 + (N - df + 0.5) / (df + 0.5)). Términos de la consulta
sin repetir. Sin stemming; stopwords en inglés de scikit-learn.
"""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b",
                                   stop_words="english", dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        coo = tf.tocoo()
        denom = coo.data + k1 * (1 - b + b * dl[coo.row] / dl.mean())
        w = coo.data * (k1 + 1) / denom * idf[coo.col]
        self.weights = sparse.csc_matrix((w, (coo.row, coo.col)), shape=tf.shape)

    def scores(self, query):
        cols = self.vec.transform([query]).indices
        if len(cols) == 0:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, cols].sum(axis=1)).ravel()


def topk(scores, k):
    """Índices de los k mayores puntajes, de mayor a menor."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]
