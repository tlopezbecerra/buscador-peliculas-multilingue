"""Análisis de los resultados por consulta de src.evaluate.

    python -m src.analyze --split dev --methods bm25,dense,rrf
    python -m src.analyze --split dev --methods bm25,dense,rrf --cases   # además arma results/cases_dev.csv

Con 150 consultas, las diferencias chicas entre métodos pueden ser azar. Acá se calculan:
- intervalos de confianza del 95 % por bootstrap sobre consultas (semilla fija);
- diferencias pareadas entre métodos, con su intervalo (mismas consultas remuestreadas);
- cuántas consultas resuelve cada método entre los 10 primeros y cuánto se solapan;
- resultados por tercil de largo de consulta;
- con --cases, un CSV con el texto de cada consulta, el título de la página correcta y la
  posición que le dio cada método, para revisar errores a mano.
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

METRICS = ["recall@10", "recall@100", "recall@1000", "mrr", "ndcg@10", "ndcg@1000"]
N_BOOT = 10000


def load_per_query(results_dir, method, split, suffix=""):
    """{qid: fila} con los números convertidos; gold_rank None si no apareció en el top 1000."""
    path = Path(results_dir) / f"per_query_{method}_{split}{suffix}.csv"
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            row = {m: float(r[m]) for m in METRICS}
            row["query_chars"] = int(r["query_chars"])
            row["gold"] = r["gold"]
            row["gold_rank"] = int(r["gold_rank"]) if r["gold_rank"] not in ("", "None") else None
            rows[r["qid"]] = row
    return rows


def check_against_summary(results_dir, method, split, rows, suffix=""):
    """Las medias del CSV por consulta tienen que coincidir con summary_*.json."""
    summary = json.loads((Path(results_dir) / f"summary_{method}_{split}{suffix}.json").read_text())
    for m in METRICS:
        mean = sum(r[m] for r in rows.values()) / len(rows)
        if abs(mean - summary[m]) > 1e-9:
            raise ValueError(f"{method} {m}: el CSV da {mean} y el resumen {summary[m]}")
    if summary["n_queries"] != len(rows):
        raise ValueError(f"{method}: {len(rows)} filas y n_queries={summary['n_queries']}")


def _boot_idx(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci(values, idx):
    """Media y límites del 95 % por percentiles, con los índices de remuestreo dados."""
    v = np.asarray(values, dtype=float)
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze(runs, n_boot=N_BOOT, seed=0):
    """runs: {método: {qid: fila}}, todos con las mismas consultas. Devuelve un dict."""
    methods = list(runs)
    qids = sorted(runs[methods[0]])
    for m in methods:
        if sorted(runs[m]) != qids:
            raise ValueError(f"{m} no tiene las mismas consultas que {methods[0]}")
    n = len(qids)
    idx = _boot_idx(n, n_boot, seed)
    vec = {m: {k: np.array([runs[m][q][k] for q in qids]) for k in METRICS} for m in methods}

    out = {"n_queries": n, "n_boot": n_boot, "seed": seed, "ci": {}, "paired": {}, "hits": {}, "by_length": {}}
    for m in methods:
        out["ci"][m] = {k: dict(zip(("mean", "lo", "hi"), ci(vec[m][k], idx))) for k in METRICS}
        out["hits"][m] = {
            "in_top10": int((vec[m]["recall@10"] > 0).sum()),
            "not_in_top1000": int(sum(runs[m][q]["gold_rank"] is None for q in qids)),
        }
    for a, b in combinations(methods, 2):
        out["paired"][f"{b} - {a}"] = {}
        for k in ("recall@10", "mrr", "ndcg@10", "ndcg@1000"):
            d = vec[b][k] - vec[a][k]
            mean, lo, hi = ci(d, idx)
            out["paired"][f"{b} - {a}"][k] = {
                "mean": mean, "lo": lo, "hi": hi,
                "queries_b_better": int((d > 0).sum()), "queries_a_better": int((d < 0).sum()),
                "ties": int((d == 0).sum()),
            }
        ha, hb = vec[a]["recall@10"] > 0, vec[b]["recall@10"] > 0
        out["hits"][f"overlap {a}/{b}"] = {
            "both": int((ha & hb).sum()), f"only_{a}": int((ha & ~hb).sum()),
            f"only_{b}": int((~ha & hb).sum()), "neither": int((~ha & ~hb).sum()),
        }
    chars = np.array([runs[methods[0]][q]["query_chars"] for q in qids])
    order = np.lexsort((np.arange(n), chars))
    for name, grp in zip(("corto", "medio", "largo"), np.array_split(order, 3)):
        out["by_length"][name] = {
            "n": int(len(grp)), "chars_min": int(chars[grp].min()), "chars_max": int(chars[grp].max()),
            **{m: {k: float(vec[m][k][grp].mean()) for k in ("recall@10", "mrr")} for m in methods},
        }
    return out


def to_markdown(res):
    L = [f"{res['n_queries']} consultas, intervalo del 95 % por bootstrap ({res['n_boot']} remuestreos, semilla {res['seed']}).", ""]
    L += ["| Método | Recall@10 | MRR | nDCG@10 | nDCG@1000 |", "|---|---|---|---|---|"]
    for m, d in res["ci"].items():
        L.append(f"| {m} | " + " | ".join(
            f"{d[k]['mean']:.3f} [{d[k]['lo']:.3f}; {d[k]['hi']:.3f}]" for k in ("recall@10", "mrr", "ndcg@10", "ndcg@1000")) + " |")
    L += ["", "Diferencias pareadas (media y intervalo; si el intervalo incluye 0 no se puede descartar el azar):", "",
          "| Comparación | Recall@10 | MRR | nDCG@10 | nDCG@1000 |", "|---|---|---|---|---|"]
    for name, d in res["paired"].items():
        L.append(f"| {name} | " + " | ".join(
            f"{d[k]['mean']:+.3f} [{d[k]['lo']:+.3f}; {d[k]['hi']:+.3f}]" for k in ("recall@10", "mrr", "ndcg@10", "ndcg@1000")) + " |")
    L += ["", "Respuesta correcta en el top 10 y fuera del top 1000:", ""]
    for m in res["ci"]:
        h = res["hits"][m]
        L.append(f"- {m}: {h['in_top10']} en el top 10; {h['not_in_top1000']} fuera del top 1000")
    for name, d in res["hits"].items():
        if name.startswith("overlap"):
            L.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in d.items()))
    L += ["", "Por largo de consulta (terciles):", "", "| Grupo | Caracteres | " + " | ".join(f"{m} R@10 / MRR" for m in res["ci"]) + " |",
          "|---|---|" + "---|" * len(res["ci"])]
    for name, g in res["by_length"].items():
        L.append(f"| {name} (n={g['n']}) | {g['chars_min']}-{g['chars_max']} | " + " | ".join(
            f"{g[m]['recall@10']:.3f} / {g[m]['mrr']:.3f}" for m in res["ci"]) + " |")
    return "\n".join(L)


def build_cases(queries_text, gold_titles, runs):
    """Filas para revisar a mano: texto, título correcto y posición de cada método."""
    methods = list(runs)
    rows = []
    for qid in sorted(runs[methods[0]]):
        ranks = {m: runs[m][qid]["gold_rank"] for m in methods}
        found = {m: r for m, r in ranks.items() if r is not None}
        rows.append({
            "qid": qid, "gold_title": gold_titles.get(runs[methods[0]][qid]["gold"].split("|")[0], ""),
            "best": min(found, key=found.get) if found and len(set(found.values())) > 1 else ("empate" if found else "ninguno"),
            **{f"rank_{m}": ("" if ranks[m] is None else ranks[m]) for m in methods},
            "query": queries_text[qid],
        })
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--split", default="dev")
    p.add_argument("--methods", default="bm25,dense,rrf")
    p.add_argument("--suffix", default="", help="'_es' para los resultados en español")
    p.add_argument("--cases", action="store_true", help="arma results/cases_<split>.csv (necesita data/)")
    p.add_argument("--data", default="data/trec_tot_2023")
    p.add_argument("--fields", default="title,text")
    args = p.parse_args(argv)

    methods = args.methods.split(",")
    runs = {}
    for m in methods:
        runs[m] = load_per_query(args.results, m, args.split, args.suffix)
        check_against_summary(args.results, m, args.split, runs[m], args.suffix)
    res = analyze(runs)
    out = Path(args.results)
    (out / f"analysis_{args.split}{args.suffix}.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / f"analysis_{args.split}{args.suffix}.md").write_text(md + "\n")
    print(md)

    if args.cases:
        from .data import load_corpus, load_queries, query_text
        queries = load_queries(Path(args.data) / f"{args.split}.zip")
        texts = {q["id"]: query_text(q, tuple(args.fields.split(","))) for q in queries}
        ids, docs = load_corpus(Path(args.data) / "corpus.jsonl.zip")
        wanted = {r["gold"].split("|")[0] for r in runs[methods[0]].values()}
        titles = {i: d.split("\n", 1)[0] for i, d in zip(ids, docs) if i in wanted}
        rows = build_cases(texts, titles, runs)
        with open(out / f"cases_{args.split}{args.suffix}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{len(rows)} casos en {out / f'cases_{args.split}{args.suffix}.csv'}")
    return res


if __name__ == "__main__":
    main()
