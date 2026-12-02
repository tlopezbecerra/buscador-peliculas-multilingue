"""Pruebas de src.analyze con resultados de juguete (no son resultados del trabajo)."""
import csv
import json

import pytest

from src.analyze import (METRICS, analyze, build_cases, check_against_summary, ci, _boot_idx,
                         load_per_query, main, to_markdown)


def _row(r10, mrr, rank, chars, gold="1"):
    return {"recall@10": r10, "recall@100": 1.0 if rank else 0.0, "recall@1000": 1.0 if rank else 0.0,
            "mrr": mrr, "ndcg@10": r10 * 0.5, "ndcg@1000": 0.25 if rank else 0.0,
            "gold_rank": rank, "query_chars": chars, "gold": gold}


# método a acierta q1 y q2 en el top 10; método b acierta q1 y q3
A = {"q1": _row(1.0, 1.0, 1, 10), "q2": _row(1.0, 0.5, 2, 20), "q3": _row(0.0, 0.0, None, 30),
     "q4": _row(0.0, 0.0, None, 40), "q5": _row(0.0, 0.02, 50, 50), "q6": _row(0.0, 0.0, None, 60)}
B = {"q1": _row(1.0, 1.0, 1, 10), "q2": _row(0.0, 0.1, 10 + 1, 20), "q3": _row(1.0, 0.5, 2, 30),
     "q4": _row(0.0, 0.0, None, 40), "q5": _row(0.0, 0.0, None, 50), "q6": _row(0.0, 0.0, None, 60)}


def _write(tmp_path, method, rows, split="dev", mutate_summary=False):
    with open(tmp_path / f"per_query_{method}_{split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "query_chars", "gold"] + METRICS + ["gold_rank"])
        for q, r in rows.items():
            w.writerow([q, r["query_chars"], r["gold"]] + [r[m] for m in METRICS] +
                       ["" if r["gold_rank"] is None else r["gold_rank"]])
    summary = {m: sum(r[m] for r in rows.values()) / len(rows) for m in METRICS}
    if mutate_summary:
        summary["mrr"] += 0.01
    summary["n_queries"] = len(rows)
    (tmp_path / f"summary_{method}_{split}.json").write_text(json.dumps(summary))


def test_ci_constant_values_collapse_to_the_mean():
    idx = _boot_idx(6, 500, 0)
    assert ci([0.5] * 6, idx) == (0.5, 0.5, 0.5)


def test_ci_brackets_the_mean_and_stays_in_range():
    idx = _boot_idx(6, 2000, 0)
    mean, lo, hi = ci([0, 0, 0, 1, 1, 1], idx)
    assert mean == 0.5 and 0 <= lo <= 0.5 <= hi <= 1 and lo < hi


def test_analyze_overlap_and_counts():
    res = analyze({"a": A, "b": B}, n_boot=200)
    assert res["hits"]["a"] == {"in_top10": 2, "not_in_top1000": 3}
    assert res["hits"]["b"] == {"in_top10": 2, "not_in_top1000": 3}
    assert res["hits"]["overlap a/b"] == {"both": 1, "only_a": 1, "only_b": 1, "neither": 3}


def test_analyze_paired_difference_exact():
    res = analyze({"a": A, "b": B}, n_boot=200)
    d = res["paired"]["b - a"]["mrr"]
    # b - a por consulta: 0, -0.4, 0.5, 0, -0.02, 0 -> media 0.08/6
    assert d["mean"] == pytest.approx(0.08 / 6)
    assert (d["queries_b_better"], d["queries_a_better"], d["ties"]) == (1, 2, 3)


def test_analyze_by_length_terciles():
    res = analyze({"a": A, "b": B}, n_boot=100)
    g = res["by_length"]
    assert [g[k]["n"] for k in ("corto", "medio", "largo")] == [2, 2, 2]
    assert (g["corto"]["chars_min"], g["corto"]["chars_max"]) == (10, 20)
    assert g["corto"]["a"]["recall@10"] == 1.0 and g["largo"]["a"]["recall@10"] == 0.0
    assert (g["medio"]["b"]["recall@10"]) == 0.5


def test_analyze_is_deterministic_and_rejects_different_queries():
    assert analyze({"a": A, "b": B}, n_boot=100) == analyze({"a": A, "b": B}, n_boot=100)
    with pytest.raises(ValueError, match="mismas consultas"):
        analyze({"a": A, "b": {k: v for k, v in B.items() if k != "q6"}}, n_boot=10)


def test_load_per_query_and_summary_check(tmp_path):
    _write(tmp_path, "a", A)
    rows = load_per_query(tmp_path, "a", "dev")
    assert rows["q3"]["gold_rank"] is None and rows["q5"]["gold_rank"] == 50
    check_against_summary(tmp_path, "a", "dev", rows)
    _write(tmp_path, "a", A, mutate_summary=True)
    with pytest.raises(ValueError, match="mrr"):
        check_against_summary(tmp_path, "a", "dev", rows)


def test_build_cases_best_method():
    runs = {"a": {"q1": _row(1, 1, 3, 5), "q2": _row(0, 0, None, 5), "q3": _row(1, 1, 2, 5)},
            "b": {"q1": _row(1, 1, 1, 5), "q2": _row(0, 0, None, 5), "q3": _row(1, 1, 2, 5)}}
    rows = {r["qid"]: r for r in build_cases({"q1": "x", "q2": "y", "q3": "z"}, {"1": "Titulo"}, runs)}
    assert rows["q1"]["best"] == "b" and rows["q1"]["rank_a"] == 3 and rows["q1"]["gold_title"] == "Titulo"
    assert rows["q2"]["best"] == "ninguno" and rows["q2"]["rank_a"] == ""
    assert rows["q3"]["best"] == "empate"


def test_main_writes_analysis_files(tmp_path):
    _write(tmp_path, "a", A)
    _write(tmp_path, "b", B)
    res = main(["--results", str(tmp_path), "--methods", "a,b"])
    assert res["n_queries"] == 6
    assert (tmp_path / "analysis_dev.json").exists()
    assert "| a |" in (tmp_path / "analysis_dev.md").read_text()
    assert "Diferencias pareadas" in to_markdown(res)


def test_build_prediction_rows():
    from src.predictions import build_rows
    queries = [{"id": "q1"}, {"id": "q2"}]
    runs = [["a", "b", "c"], ["x", "y", "z"]]
    qrels = {"q1": {"b"}, "q2": {"gold"}}
    titles = {"a": "Peli A", "b": "Peli B", "gold": "Peli Oro"}
    r1, r2 = build_rows(queries, ["t1", "t2"], runs, qrels, titles, n=2)
    assert (r1["acierto_top10"], r1["posicion_correcta"], r1["propuesta_2"]) == ("sí", 2, "Peli B")
    assert (r2["acierto_top10"], r2["posicion_correcta"], r2["titulo_correcto"]) == ("no", "fuera del top 1000", "Peli Oro")
    assert "propuesta_3" not in r1 and r2["propuesta_1"] == "x"
