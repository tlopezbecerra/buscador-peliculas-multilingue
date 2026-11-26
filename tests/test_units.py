"""Pruebas unitarias. Los textos y listas de acá son fixtures mínimos para probar el
código; NO se usan en ningún resultado del trabajo (los resultados salen solo de los
datos reales de TREC ToT 2023)."""
import math

import numpy as np

from src.bm25 import BM25, topk
from src.evaluate import rrf
from src.metrics import gold_rank, mrr, ndcg_at_k, recall_at_k


def test_metrics_single_relevant():
    ranking = ["a", "b", "c", "d"]
    assert recall_at_k(ranking, {"c"}, 2) == 0.0
    assert recall_at_k(ranking, {"c"}, 3) == 1.0
    assert mrr(ranking, {"c"}) == 1 / 3
    # dcg = 1/log2(4) = 0.5 ; idcg = 1/log2(2) = 1
    assert math.isclose(ndcg_at_k(ranking, {"c"}, 10), 0.5)
    assert gold_rank(ranking, {"c"}) == 3


def test_metrics_two_relevant():
    ranking = ["a", "b", "c"]
    rel = {"a", "c"}
    assert recall_at_k(ranking, rel, 1) == 0.5
    assert recall_at_k(ranking, rel, 3) == 1.0
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(ndcg_at_k(ranking, rel, 3), dcg / idcg)


def test_metrics_not_found():
    assert mrr(["a", "b"], {"z"}) == 0.0
    assert ndcg_at_k(["a", "b"], {"z"}, 10) == 0.0
    assert gold_rank(["a", "b"], {"z"}) is None


def _bm25_reference(docs, query_terms, k1=1.2, b=0.75):
    """BM25 Lucene escrito con bucles, directo de la definición."""
    toks = [d.lower().split() for d in docs]
    n = len(docs)
    avgdl = sum(len(t) for t in toks) / n
    out = []
    for t in toks:
        s = 0.0
        for q in set(query_terms):
            df = sum(q in x for x in toks)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = t.count(q)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avgdl))
        out.append(s)
    return out


def test_bm25_matches_definition():
    docs = ["red apple", "green apple apple", "blue car"]
    got = BM25(docs).scores("apple")
    assert np.allclose(got, _bm25_reference(docs, ["apple"]), atol=1e-6)
    assert got[1] > got[0] > got[2] == 0


def test_bm25_ignores_stopwords_and_unknown_terms():
    bm = BM25(["the red apple", "a blue car"])
    assert np.all(bm.scores("the a of") == 0)
    assert np.all(bm.scores("zzzz") == 0)


def test_topk_order_and_bounds():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert list(topk(s, 3)) == [1, 3, 2]
    assert list(topk(s, 100)) == [1, 3, 2, 0]


def test_rrf_order():
    # b: 1/62 + 1/61 ; a: 1/61 ; c: 1/62
    assert rrf([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]
