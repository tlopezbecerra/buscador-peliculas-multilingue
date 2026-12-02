# Buscador semántico multilingüe de películas

TP Integrador: "De una situación real a una solución de IA". Entrega: 2 de diciembre de 2026, 23:59.

## Problema

Mucha gente recuerda escenas de una película pero no su título. El sistema recibe una descripción en cualquier idioma y devuelve 10 títulos candidatos para que la persona revise y decida.

## Datos (procedencia)

TREC Tip-of-the-Tongue 2023 (Arguello, Bhargav, Diaz, Kanoulas y Mitra), publicado en Zenodo, registro 11104912, licencia CC BY 4.0: https://zenodo.org/records/11104912

- `corpus.jsonl.zip` (~950 MB): ~231 mil páginas de Wikipedia de obras audiovisuales. Campos: `doc_id` (id de página de Wikipedia), `page_title`, `text`, `wikidata_id`, `wikidata_classes`, `sections`, `infoboxes`, `page_source`.
- `train.zip`, `dev.zip`, `test.zip`: 150 consultas cada uno. Son posts reales del foro "I Remember This Movie" (dataset MS-ToT). `train` y `dev` traen sus qrels; `test` no.
- Guía del track con los formatos: https://trec-tot.github.io/guidelines-2023
- Las consultas se cargan solo con `id`, `title` y `text`. Los campos que revelan la respuesta (`wikipedia_id`, `imdb_url`, etc.) se descartan en `src/data.py`.
- Condiciones del track: no usar datos del repo de GitHub de MS-ToT ni de iRememberThisMovie.com más allá de lo que trae el track, y documentar los datos usados. Este proyecto usa solo los archivos del track.
- El texto del corpus viene de Wikipedia (licencia CC BY-SA, a citar en el informe).
- Los datos NO se suben al repo: `scripts/download_data.py` los descarga.
- Español: subconjunto de ~30 consultas traducido y revisado a mano (a completar).

## Enfoque

1. Baseline: BM25 (`src/bm25.py`).
2. Modelo principal: BGE-M3, embeddings multilingües preentrenados, sin ajuste fino (`src/dense.py`).
3. Combinación de ambos con Reciprocal Rank Fusion.
4. Configuración elegida con `train`/`dev`; resultados finales una sola vez con `--final`.
5. Métricas: Recall@10/100/1000, MRR, nDCG@10, nDCG@1000 (`src/metrics.py`).

## Estructura

```
scripts/download_data.py   descarga de datos
src/data.py                carga de corpus, consultas y qrels
src/bm25.py                BM25 con matrices ralas
src/dense.py               embeddings BGE-M3 (por shards, reanudable)
src/metrics.py             métricas
src/evaluate.py            evaluación por método y split
src/spanish_template.py    plantilla para traducir consultas al español
src/predictions.py          lista los 10 títulos que propone el sistema por consulta
notebooks/colab_run.ipynb  celdas para correr todo en Colab
tests/                     pruebas (datos de juguete, solo para probar el código)
data/                      datos descargados (ignorado por git)
results/                   métricas y detalle por consulta
report/                    informe PDF
REGISTRO_USO_IA.md              registro del uso de IA para la declaración del informe
```

## Cómo reproducir

```bash
pip install -r requirements.txt
python -m pytest                                   # 23 pruebas, segundos
python scripts/download_data.py                    # ~1 GB
python -m src.evaluate --split dev --method bm25   # baseline
```

Embeddings (necesita GPU; en Colab con GPU T4):

```bash
python -m src.dense --limit 1000 --out results/embeddings_test   # mide el tiempo
python -m src.dense --out results/embeddings                     # corpus completo, reanudable
python -m src.evaluate --split dev --method dense
python -m src.evaluate --split dev --method rrf
```

En Colab conviene usar una carpeta de Google Drive como `--out` (y `--emb-dir` al evaluar) para no perder los embeddings si se corta la sesión. `notebooks/colab_run.ipynb` ya trae todas estas celdas en orden.

Español (consultas traducidas a mano):

```bash
python -m src.spanish_template --split test --n 30     # elige 30 consultas con semilla fija y arma el CSV
# completar title_es y text_es en data/es/queries_es.csv
python -m src.evaluate --split test --method dense --queries-es data/es/queries_es.csv --final
```

## Estado

Los resultados, el análisis y los casos de errores están en `results/`. El informe en PDF está en `Informe/`.

