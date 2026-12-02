"""Evalúa un método de búsqueda sobre un split y guarda métricas y detalle por consulta.

    python -m src.evaluate --split dev --method bm25
    python -m src.evaluate --split dev --method dense
    python -m src.evaluate --split dev --method rrf
    python -m src.evaluate --split test --method dense --final   # solo con la configuración ya fijada

Las consultas son título + texto del post (--fields para cambiarlo). El método rrf
combina BM25 y denso con Reciprocal Rank Fusion (k=60).
"""
import argparse
import csv
import json
from pathlib import Path

from .bm25 import BM25, topk
from .data import load_corpus, load_qrels, load_queries, query_text
from .metrics import gold_rank, mrr, ndcg_at_k, recall_at_k

DEPTH = 1000
METRICS = ["recall@10", "recall@100", "recall@1000", "mrr", "ndcg@10", "ndcg@1000"]


def rrf(rankings, k=60, depth=DEPTH):
    score = {}
    for ranking in rankings:
        for pos, d in enumerate(ranking, start=1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + pos)
    return sorted(score, key=score.get, reverse=True)[:depth]


def score_query(ranking, relevant):
    return {
        "recall@10": recall_at_k(ranking, relevant, 10),
        "recall@100": recall_at_k(ranking, relevant, 100),
        "recall@1000": recall_at_k(ranking, relevant, 1000),
        "mrr": mrr(ranking, relevant),
        "ndcg@10": ndcg_at_k(ranking, relevant, 10),
        "ndcg@1000": ndcg_at_k(ranking, relevant, 1000),
        "gold_rank": gold_rank(ranking, relevant),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/trec_tot_2023")
    p.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    p.add_argument("--method", choices=["bm25", "dense", "rrf"], required=True)
    p.add_argument("--fields", default="title,text")
    p.add_argument("--queries-es", default=None,
                   help="CSV con la traducción (columnas id,title_es,text_es); evalúa solo esas consultas")
    p.add_argument("--emb-dir", default="results/embeddings")
    p.add_argument("--out", default="results")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--final", action="store_true", help="necesario para evaluar en test")
    args = p.parse_args(argv)

    if args.split == "test" and not args.final:
        raise SystemExit("test se evalúa una sola vez, con la configuración ya fijada: agregá --final")
    data = Path(args.data)
    queries = load_queries(data / f"{args.split}.zip")
    if args.queries_es:
        with open(args.queries_es, newline="", encoding="utf-8") as f:
            es = {r["id"]: r for r in csv.DictReader(f)}
        queries = [{"id": q["id"], "title": es[q["id"]]["title_es"], "text": es[q["id"]]["text_es"]}
                   for q in queries if q["id"] in es]
        if not queries:
            raise SystemExit("ninguna consulta del CSV pertenece a este split")
        empty = [q["id"] for q in queries if not (q["title"] + q["text"]).strip()]
        if empty:
            raise SystemExit(f"faltan traducciones para {len(empty)} consultas (ej. {empty[:3]})")
    qrels = load_qrels(data / ("2023-qrels.txt" if args.split == "test" else f"{args.split}.zip"))
    missing = [q["id"] for q in queries if q["id"] not in qrels]
    if missing:
        raise SystemExit(f"{len(missing)} consultas sin qrels (ej. {missing[:3]}); falta el archivo de relevancias (2023-qrels.txt)")
    texts = [query_text(q, tuple(args.fields.split(","))) for q in queries]

    bm25_runs = dense_runs = None
    ids = None
    if args.method in ("bm25", "rrf"):
        ids, docs = load_corpus(data / "corpus.jsonl.zip")
        bm25 = BM25(docs)
        del docs
        bm25_runs = [[ids[i] for i in topk(bm25.scores(t), DEPTH)] for t in texts]
    if args.method in ("dense", "rrf"):
        from .dense import encode, load_embeddings, load_model
        emb_ids, mat = load_embeddings(args.emb_dir)
        if ids is not None and emb_ids != ids:
            raise SystemExit("los doc_ids de los embeddings no coinciden con el corpus")
        ids = emb_ids
        q_emb = encode(load_model(args.max_len), texts)
        dense_runs = [[ids[i] for i in topk(mat @ e, DEPTH)] for e in q_emb]

    if args.method == "bm25":
        runs = bm25_runs
    elif args.method == "dense":
        runs = dense_runs
    else:
        runs = [rrf([b, d]) for b, d in zip(bm25_runs, dense_runs)]

    rows = []
    for q, text, ranking in zip(queries, texts, runs):
        rows.append({"qid": q["id"], "query_chars": len(text), "gold": "|".join(sorted(qrels[q["id"]])),
                     **score_query(ranking, qrels[q["id"]])})
    summary = {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}
    summary.update({"n_queries": len(rows), "method": args.method, "split": args.split, "fields": args.fields})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_{args.split}" + ("_es" if args.queries_es else "")
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    with open(out / f"per_query_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
