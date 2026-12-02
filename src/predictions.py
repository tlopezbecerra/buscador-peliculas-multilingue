"""Lista, para cada consulta, los 10 títulos que propone el sistema y si acertó.

    python -m src.predictions --split dev --method rrf --emb-dir $EMB
    python -m src.predictions --split test --method rrf --emb-dir $EMB --final

Escribe results/predictions_<método>_<split>.csv (se abre con Excel o Google Sheets).
No cambia ninguna métrica: usa los mismos rankings que src.evaluate.
"""
import argparse
import csv
from pathlib import Path

from .bm25 import BM25, topk
from .data import load_corpus, load_qrels, load_queries, query_text
from .evaluate import DEPTH, rrf


def build_rows(queries, texts, runs, qrels, titles, n=10):
    """Una fila por consulta: respuesta correcta, posición, acierto y los n títulos propuestos."""
    rows = []
    for q, text, ranking in zip(queries, texts, runs):
        gold = sorted(qrels[q["id"]])
        pos = next((i for i, d in enumerate(ranking, 1) if d in qrels[q["id"]]), None)
        row = {"qid": q["id"], "acierto_top10": "sí" if pos and pos <= n else "no",
               "posicion_correcta": pos or "fuera del top 1000",
               "titulo_correcto": " | ".join(titles.get(g, g) for g in gold),
               "consulta": text[:300].replace("\n", " ")}
        for i, d in enumerate(ranking[:n], 1):
            row[f"propuesta_{i}"] = titles.get(d, d)
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/trec_tot_2023")
    p.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    p.add_argument("--method", choices=["bm25", "dense", "rrf"], default="rrf")
    p.add_argument("--fields", default="title,text")
    p.add_argument("--emb-dir", default="results/embeddings")
    p.add_argument("--out", default="results")
    p.add_argument("--final", action="store_true", help="necesario para test")
    args = p.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("para test agregá --final")

    data = Path(args.data)
    queries = load_queries(data / f"{args.split}.zip")
    qrels = load_qrels(data / ("2023-qrels.txt" if args.split == "test" else f"{args.split}.zip"))
    texts = [query_text(q, tuple(args.fields.split(","))) for q in queries]
    ids, docs = load_corpus(data / "corpus.jsonl.zip")
    titles = {i: d.split("\n", 1)[0] for i, d in zip(ids, docs)}

    bm25_runs = dense_runs = None
    if args.method in ("bm25", "rrf"):
        bm25 = BM25(docs)
        bm25_runs = [[ids[i] for i in topk(bm25.scores(t), DEPTH)] for t in texts]
    del docs
    if args.method in ("dense", "rrf"):
        from .dense import encode, load_embeddings, load_model
        emb_ids, mat = load_embeddings(args.emb_dir)
        if emb_ids != ids:
            raise SystemExit("los doc_ids de los embeddings no coinciden con el corpus")
        q_emb = encode(load_model(), texts)
        dense_runs = [[ids[i] for i in topk(mat @ e, DEPTH)] for e in q_emb]
    runs = (bm25_runs if args.method == "bm25" else dense_runs if args.method == "dense"
            else [rrf([b, d]) for b, d in zip(bm25_runs, dense_runs)])

    rows = build_rows(queries, texts, runs, qrels, titles)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"predictions_{args.method}_{args.split}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['acierto_top10'] == 'sí' for r in rows)} aciertos en el top 10 de {len(rows)} consultas -> {path}")


if __name__ == "__main__":
    main()
