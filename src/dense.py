"""Embeddings densos con BGE-M3 (recomendado por el docente), sin ajuste fino.

Pensado para correr en Colab con GPU. NO se pudo ejecutar en el entorno donde se
escribió (sin acceso a Hugging Face): la primera corrida real es el paso de medición.

Medir tiempo con 1.000 páginas (en una carpeta aparte, para no mezclar shards):
    python -m src.dense --limit 1000 --out results/embeddings_test
Corpus completo (se puede cortar y reanudar: salta los shards ya guardados):
    python -m src.dense --out results/embeddings
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-m3"


def load_model(max_len=512):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    model.max_seq_length = max_len
    if model.device.type == "cuda":
        model.half()
    return model


def encode(model, texts, batch_size=32):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True)


def embed_corpus(corpus_zip, out_dir, max_len=512, shard_size=20000, limit=None, batch_size=32):
    from .data import load_corpus
    ids, texts = load_corpus(corpus_zip)
    if limit:
        ids, texts = ids[:limit], texts[:limit]
    texts = [t[: max_len * 6] for t in texts]  # tope de caracteres antes de tokenizar
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "doc_ids.json").write_text(json.dumps(ids))
    model = load_model(max_len)
    t0, done = time.time(), 0
    for start in range(0, len(texts), shard_size):
        shard = out / f"shard_{start // shard_size:04d}.npy"
        if shard.exists():
            continue
        emb = encode(model, texts[start:start + shard_size], batch_size)
        np.save(shard, emb.astype(np.float16))
        done += len(emb)
        print(f"{done} docs en {time.time() - t0:.0f} s ({done / (time.time() - t0):.1f} docs/s)")


def load_embeddings(emb_dir):
    d = Path(emb_dir)
    ids = json.loads((d / "doc_ids.json").read_text())
    mat = np.concatenate([np.load(f) for f in sorted(d.glob("shard_*.npy"))]).astype(np.float32)
    if len(mat) != len(ids):
        raise ValueError(f"{len(mat)} embeddings para {len(ids)} documentos: faltan shards")
    return ids, mat


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/trec_tot_2023/corpus.jsonl.zip")
    p.add_argument("--out", default="results/embeddings")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    embed_corpus(a.corpus, a.out, a.max_len, limit=a.limit)
