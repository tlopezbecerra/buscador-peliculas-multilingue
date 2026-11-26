"""Métricas de recuperación con relevancia binaria.

`ranking` es la lista de doc_ids ordenada de mejor a peor; `relevant` es un set.
MRR y nDCG@1000 miran hasta la profundidad que tenga `ranking` (usar 1000).
"""
import math


def recall_at_k(ranking, relevant, k):
    return len(set(ranking[:k]) & relevant) / len(relevant)


def mrr(ranking, relevant):
    for i, d in enumerate(ranking, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking, relevant, k):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranking[:k], start=1) if d in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


def gold_rank(ranking, relevant):
    """Posición (desde 1) de la primera respuesta correcta, o None si no aparece."""
    for i, d in enumerate(ranking, start=1):
        if d in relevant:
            return i
    return None
