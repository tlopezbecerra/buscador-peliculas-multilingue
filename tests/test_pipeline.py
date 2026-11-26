"""Prueba de punta a punta del camino BM25 con un dataset de juguete que imita el
esquema de TREC ToT 2023. Es solo un fixture para probar el código; no produce
ningún resultado del trabajo."""
import csv
import json
import zipfile

import pytest

from src.data import load_qrels, load_queries
from src.evaluate import main

CORPUS = [
    (10, "Amnesia Hotel", "A man wakes up in a hotel with no memory and is chased"),
    (11, "Space Voyage", "Astronauts travel to a distant planet and lose contact with earth"),
    (12, "Cooking Show", "A chef competes in a kitchen to win a restaurant"),
    (13, "Ocean Heist", "A crew robs a casino ship in the middle of the ocean"),
    (14, "Haunted Farm", "A family moves into a farm haunted by ghosts"),
    (15, "Desert Race", "Drivers race cars across the desert for a prize"),
]
QUERIES = [
    ("q1", "Man with no memory", "A man wakes in a hotel and someone chases him", 10),
    ("q2", "Astronauts", "astronauts lose contact on a distant planet", 11),
]


def _write_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)


@pytest.fixture
def dataset(tmp_path):
    corpus = "\n".join(json.dumps({"doc_id": i, "page_title": t, "text": x, "wikidata_id": "Q1",
                                   "wikidata_classes": [], "sections": [], "infoboxes": [],
                                   "page_source": ""}) for i, t, x in CORPUS)
    _write_zip(tmp_path / "corpus.jsonl.zip", {"corpus.jsonl": corpus})
    queries = "\n".join(json.dumps({"id": qid, "url": "u", "domain": "movie", "title": t, "text": x,
                                    "wikipedia_id": gold, "wikipedia_url": "w", "wikidata_id": "Q2",
                                    "imdb_url": "i", "sentence_annotations": []})
                        for qid, t, x, gold in QUERIES)
    qrels = "\n".join(f"{qid} 0 {gold} 1\n{qid} 0 999 0" for qid, _, _, gold in QUERIES)
    _write_zip(tmp_path / "dev.zip", {"dev/queries.jsonl": queries, "dev/qrel.txt": qrels})
    _write_zip(tmp_path / "test.zip", {"queries.jsonl": queries})
    return tmp_path


def test_queries_drop_answer_fields(dataset):
    qs = load_queries(dataset / "dev.zip")
    assert set(qs[0]) == {"id", "title", "text"}


def test_qrels_ignore_nonrelevant(dataset):
    assert load_qrels(dataset / "dev.zip") == {"q1": {"10"}, "q2": {"11"}}


def test_bm25_end_to_end(dataset, tmp_path):
    out = tmp_path / "out"
    s = main(["--data", str(dataset), "--split", "dev", "--method", "bm25", "--out", str(out)])
    assert s["n_queries"] == 2
    assert s["mrr"] == 1.0 and s["recall@10"] == 1.0
    assert (out / "per_query_bm25_dev.csv").exists()


def test_test_split_needs_final_flag(dataset):
    with pytest.raises(SystemExit, match="--final"):
        main(["--data", str(dataset), "--split", "test", "--method", "bm25"])


def test_test_split_without_qrels_fails_clearly(dataset):
    # test.zip del fixture no trae qrels y no hay 2023-qrels.txt
    with pytest.raises(FileNotFoundError):
        main(["--data", str(dataset), "--split", "test", "--method", "bm25", "--final"])


def test_spanish_template_and_override(dataset, tmp_path):
    from src.spanish_template import main as make_template

    template = tmp_path / "es.csv"
    make_template(["--data", str(dataset), "--split", "dev", "--n", "2", "--out", str(template)])
    rows = list(csv.DictReader(open(template, encoding="utf-8")))
    assert len(rows) == 2 and all(r["title_es"] == "" for r in rows)

    args = ["--data", str(dataset), "--split", "dev", "--method", "bm25", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="faltan traducciones"):
        main(args + ["--queries-es", str(template)])

    # solo q1, con un texto que apunta a OTRA película: debe usarse la traducción y bajar el MRR
    q1 = [r for r in rows if r["id"] == "q1"]
    q1[0]["title_es"], q1[0]["text_es"] = "astronautas", "astronauts lose contact on a distant planet"
    filled = tmp_path / "es_filled.csv"
    with open(filled, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(q1[0]))
        w.writeheader()
        w.writerows(q1)
    s = main(args + ["--queries-es", str(filled)])
    assert s["n_queries"] == 1 and s["mrr"] < 1.0
    assert (tmp_path / "out" / "summary_bm25_dev_es.json").exists()
