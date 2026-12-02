"""Elige N consultas al azar (semilla fija, sin mirar ningún resultado) y arma la
plantilla CSV para traducirlas al español a mano.

    python -m src.spanish_template --split dev --n 30

Completar title_es y text_es, y evaluar (en dev, sin --final) con:
    python -m src.evaluate --split dev --method bm25 --queries-es data/es/queries_es.csv --out results/es

Las traducciones usadas en el trabajo ya están en results/es/queries_es.csv.
Si se usa una herramienta de traducción o IA para el borrador, hay que declararlo en
la declaración de uso de IA del informe.
"""
import argparse
import csv
import random
from pathlib import Path

from .data import load_queries


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/trec_tot_2023")
    p.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/es/queries_es.csv")
    args = p.parse_args(argv)

    queries = sorted(load_queries(Path(args.data) / f"{args.split}.zip"), key=lambda q: q["id"])
    chosen = random.Random(args.seed).sample(queries, args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "title_en", "text_en", "title_es", "text_es"])
        for q in chosen:
            w.writerow([q["id"], q["title"], q["text"], "", ""])
    print(f"{len(chosen)} consultas en {out}: completar title_es y text_es")


if __name__ == "__main__":
    main()
