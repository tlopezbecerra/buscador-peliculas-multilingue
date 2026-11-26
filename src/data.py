"""Carga de datos de TREC ToT 2023.

Esquema tomado de https://trec-tot.github.io/guidelines-2023 (no se pudo comprobar
contra los archivos reales desde el entorno de desarrollo: ver PLAN.md).

- corpus.jsonl: doc_id, page_title, text, wikidata_id, wikidata_classes, sections,
  infoboxes, page_source. doc_id = id de página de Wikipedia.
- queries (train/dev/test .zip, un .jsonl): id, url, domain, title, text,
  wikipedia_id, wikipedia_url, wikidata_id, imdb_url, sentence_annotations.
- qrels: formato TREC "qid 0 doc_id rel" (train.zip y dev.zip los traen).

Las consultas se cargan SOLO con id, title y text: wikipedia_id, imdb_url, etc.
revelan la respuesta y nunca deben llegar al buscador. La respuesta correcta sale
únicamente de los qrels.
"""
import json
import zipfile
from pathlib import Path


def _only_member(zf: zipfile.ZipFile, suffix: str) -> str:
    names = [n for n in zf.namelist() if n.lower().endswith(suffix) and "__MACOSX" not in n]
    if len(names) != 1:
        raise ValueError(f"se esperaba 1 archivo *{suffix} en el zip y hay: {zf.namelist()}")
    return names[0]


def load_corpus(corpus_zip):
    """Devuelve (doc_ids, textos). El texto es título + texto de la página."""
    ids, texts = [], []
    with zipfile.ZipFile(corpus_zip) as zf, zf.open(_only_member(zf, ".jsonl")) as f:
        for line in f:
            d = json.loads(line)
            ids.append(str(d["doc_id"]))
            texts.append(f"{d.get('page_title') or ''}\n{d.get('text') or ''}")
    return ids, texts


def load_queries(split_zip):
    """Lista de dicts con id, title y text (nada más)."""
    out = []
    with zipfile.ZipFile(split_zip) as zf, zf.open(_only_member(zf, ".jsonl")) as f:
        for line in f:
            d = json.loads(line)
            out.append({"id": str(d["id"]), "title": d.get("title") or "", "text": d.get("text") or ""})
    return out


def query_text(q, fields=("title", "text")):
    return "\n".join(q[f] for f in fields if q[f]).strip()


def load_qrels(source):
    """source: .zip con un qrel*.txt adentro, o un .txt. Devuelve {qid: {doc_id}}."""
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = [n for n in zf.namelist() if "qrel" in n.lower() and "__MACOSX" not in n]
            if len(names) != 1:
                raise ValueError(f"se esperaba 1 qrel en {source} y hay: {zf.namelist()}")
            raw = zf.read(names[0]).decode()
    else:
        raw = source.read_text()
    qrels = {}
    for line in raw.splitlines():
        cols = line.split()
        if len(cols) >= 4 and int(cols[3]) > 0:
            qrels.setdefault(cols[0], set()).add(cols[2])
    return qrels
