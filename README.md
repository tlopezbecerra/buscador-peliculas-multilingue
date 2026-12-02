# Buscador semántico multilingüe de películas

TP Integrador: de una situación real a una solución de IA. Dada la descripción libre de una película que la persona no recuerda, el sistema devuelve 10 títulos candidatos. Compara BM25 (línea base) con embeddings multilingües BGE-M3 y con la fusión de ambos (RRF), sobre consultas reales de TREC Tip-of-the-Tongue 2023.

El informe final está en [`Informe/`](Informe/).

---

## 1. Problema y datos

### Situación

Mucha gente recuerda escenas o detalles de una película, pero no su título, y suele recurrir a un foro: describe lo que recuerda y espera que alguien la identifique. Las búsquedas por palabras fallan cuando la descripción es vaga, coloquial o está escrita en otro idioma que el del catálogo.

- **A quién le serviría:** a una persona que busca una película, o a un catálogo, plataforma o foro que quiera ayudarla.
- **Tarea concreta:** dada una descripción libre, devolver una lista ordenada de 10 candidatas.
- **Resultado útil:** que el título correcto aparezca entre esos 10 con la mayor frecuencia posible. Equivocarse cuesta poco, porque la persona revisa la lista y decide.

### Datos

Todos los datos son reales. No se usa ningún dato sintético ni generado artificialmente en los resultados.

| Qué | Fuente | Licencia |
|---|---|---|
| Consultas y corpus | [TREC Tip-of-the-Tongue 2023](https://zenodo.org/records/11104912) (Arguello, Bhargav, Diaz, Kanoulas y Mitra), Zenodo, registro 11104912 | CC BY 4.0 |
| Texto de las páginas del corpus | Wikipedia | CC BY-SA 4.0 y, en la mayoría de los textos, también GFDL |

Archivos del track:

| Archivo | Contenido | Tamaño aprox. |
|---|---|---|
| `corpus.jsonl.zip` | 231.852 páginas de Wikipedia (contadas en el archivo). Campos: `doc_id`, `page_title`, `text`, `wikidata_id`, `wikidata_classes`, `sections`, `infoboxes`, `page_source` | 950 MB |
| `train.zip` | 150 consultas con sus relevancias | 95 kB |
| `dev.zip` | 150 consultas con sus relevancias | 88 kB |
| `test.zip` | 150 consultas, sin relevancias | 79 kB |

- Las consultas son posts reales del foro "I Remember This Movie" (dataset MS-ToT). Cada una tiene una única película correcta, identificada por su página de Wikipedia.
- Las relevancias de `test` se bajan de NIST: `https://trec.nist.gov/data/tot/2023-qrels.txt`.
- Formato de los archivos: [guía del track](https://trec-tot.github.io/guidelines-2023).
- **Cómo acceder:** `python scripts/download_data.py` descarga todo a `data/trec_tot_2023/` (unos 1 GB). Los zips no se extraen: `src/data.py` los lee directamente. Los datos **no se suben al repositorio**.
- **Condiciones de uso del track:** no usar datos del repositorio de GitHub de MS-ToT ni de iRememberThisMovie.com más allá de lo que trae el track, y documentar los datos usados. Este trabajo usa solo los archivos del track.
- **Español:** `results/es/queries_es.csv` tiene 30 consultas de `dev`, elegidas al azar (semilla fija, antes de ver resultados) y traducidas al español. La traducción la hizo Claude y el autor la revisó.

---

## 2. Enfoque e implementación

### Técnica y justificación

| Método | Qué hace | Por qué |
|---|---|---|
| **BM25** (línea base) | Búsqueda por palabras sobre título y texto de la página. Variante Lucene, `k1 = 1,2`, `b = 0,75`, minúsculas, stopwords en inglés, sin stemming | Método clásico, sin entrenamiento. Sirve para medir qué aporta el modelo denso |
| **BGE-M3** (`BAAI/bge-m3`) | Un vector de 1024 dimensiones por página, preentrenado y **sin ajuste fino**. Similitud por producto interno sobre vectores normalizados | Es multilingüe (más de 100 idiomas) y tiene licencia MIT. Con 150 consultas de entrenamiento hay pocos datos para ajustar un modelo de este tamaño sin sobreajustar |
| **RRF** (Reciprocal Rank Fusion) | Combina los rankings de BM25 y BGE-M3 sumando `1 / (k + posición)` con `k = 60` | No tiene parámetros que ajustar |

### Decisiones principales

- **Descarte de campos con respuestas.** De cada consulta solo se cargan `id`, `title` y `text`. Los campos que revelan la respuesta (`wikipedia_id`, `imdb_url`, `wikidata_id`, anotaciones por oración) se descartan en `src/data.py` antes de buscar. La respuesta correcta sale únicamente de los qrels. Un test lo comprueba.
- **Representación de documentos.** Título y texto de la página. Para BGE-M3 se usan los primeros 512 tokens (el modelo admite 8192, pero recalcular los embeddings del corpus tarda horas).
- **Representación de consultas.** Título y texto del post, con la misma representación que las páginas.
- **Configuración fija antes de `test`.** Se probó una sola variante en desarrollo: consulta con título y texto frente a solo texto. Quedó título y texto. El largo de página (512), `k1`, `b` y `k` de RRF no se ajustaron. `test` se evalúa una sola vez, con la bandera `--final`, que el programa exige.
- **Profundidad.** Cada método recupera las 1.000 mejores páginas por consulta.
- **Semillas.** El bootstrap usa semilla 0 (10.000 remuestreos). La muestra de consultas en español también usa semilla 0.

### Estructura del repositorio

```
scripts/download_data.py    descarga los datos de TREC ToT 2023 (Zenodo) y los qrels de test (NIST)
src/data.py                 carga corpus, consultas y qrels; descarta los campos que revelan la respuesta
src/bm25.py                 BM25 con matrices ralas
src/dense.py                embeddings BGE-M3, por tandas y reanudables
src/metrics.py              Recall@k, MRR, nDCG@k
src/evaluate.py             evaluación por método y conjunto (RRF incluido); `test` exige --final
src/analyze.py              intervalos de confianza por bootstrap, diferencias pareadas, casos
src/predictions.py          lista los 10 títulos propuestos por consulta
src/spanish_template.py     elige 30 consultas con semilla fija y arma la plantilla de traducción
notebooks/colab_run.ipynb   la corrida completa en Colab, en orden
tests/                      23 pruebas automáticas
results/                    resúmenes, resultados por consulta, análisis y títulos propuestos
results/es/                 consultas traducidas y resultados en español
Informe/                    informe final en PDF
data/                       datos descargados (no se suben al repositorio)
```

**Scripts y módulos:**

- `scripts/download_data.py`: baja `train.zip`, `dev.zip`, `test.zip` y `corpus.jsonl.zip` desde Zenodo y `2023-qrels.txt` desde NIST. Si ya existen, los saltea.
- `src.dense`: calcula los embeddings del corpus en tandas de 20.000 páginas, en fp16, y salta las tandas ya guardadas, así que se puede cortar y reanudar. Ocupan unos 0,5 GB.
- `src.evaluate`: `--method bm25 | dense | rrf`, `--split train | dev | test`, `--fields`, `--queries-es` para evaluar las consultas traducidas, `--out` y `--emb-dir`. Escribe `summary_*.json` y `per_query_*.csv`.
- `src.analyze`: lee los resultados por consulta y escribe `analysis_*.json` y `analysis_*.md`. Con `--cases` arma `cases_*.csv` para revisar errores a mano.
- `src.predictions`: escribe `predictions_<método>_<split>.csv`, una fila por consulta, con la respuesta correcta, su posición y los 10 títulos propuestos.
- `src.spanish_template`: genera el CSV con `title_es` y `text_es` vacíos para traducir.

---

## 3. Ejecución y resultados

### Cómo reproducir

**Requisitos:** Python 3, unos 1 GB libres para los datos y una GPU para calcular los embeddings (en Colab alcanza una T4; tarda varias horas). BM25 corre sin GPU.

**1. Instalar y correr los tests** (segundos, sin descargar nada):

```bash
pip install -r requirements.txt
python -m pytest
```

Los 23 tests usan datos de juguete (*fixtures*) solo para probar el código. Ninguno de esos textos entra en los resultados del trabajo, que salen únicamente de los datos reales de TREC ToT 2023.

**2. Descargar los datos:**

```bash
python scripts/download_data.py
```

**3. Línea base BM25** (sin GPU):

```bash
python -m src.evaluate --split dev --method bm25
```

**4. Embeddings con BGE-M3** (GPU; en Colab conviene guardarlos en Google Drive para no perderlos si se corta la sesión):

```bash
python -m src.dense --limit 1000 --out results/embeddings_test   # prueba de velocidad con 1.000 páginas
python -m src.dense --out results/embeddings                     # corpus completo, reanudable
```

**5. Evaluación en desarrollo (`dev`)**, con los embeddings ya calculados:

```bash
python -m src.evaluate --split dev --method dense
python -m src.evaluate --split dev --method rrf
python -m src.analyze  --split dev --methods bm25,dense,rrf --cases
python -m src.predictions --split dev --method rrf
```

**6. Corrida única en prueba (`test`)**, solo con la configuración ya fijada. La bandera `--final` es obligatoria:

```bash
python -m src.evaluate --split test --method bm25  --final
python -m src.evaluate --split test --method dense --final
python -m src.evaluate --split test --method rrf   --final
python -m src.analyze  --split test --methods bm25,dense,rrf --cases
python -m src.predictions --split test --method rrf --final
```

Necesita `data/trec_tot_2023/2023-qrels.txt`. Si la descarga de NIST falló, `download_data.py` solo avisa y esta evaluación termina con `FileNotFoundError`.

**7. Prueba exploratoria en español** (30 consultas de `dev`, ya traducidas en `results/es/queries_es.csv`):

```bash
ES=results/es/queries_es.csv
python -m src.evaluate --split dev --method bm25  --queries-es $ES --out results/es
python -m src.evaluate --split dev --method dense --queries-es $ES --out results/es
python -m src.evaluate --split dev --method rrf   --queries-es $ES --out results/es
```

Para armar una plantilla nueva a traducir: `python -m src.spanish_template --split dev --n 30` (escribe `data/es/queries_es.csv`).

**Todo en Colab:** [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) ejecuta estos pasos en orden (GPU T4 y Google Drive). Clona este repositorio desde GitHub, así que tiene que estar subido antes de correrlo.

### Resultados

Cada consulta tiene una única película correcta. **Recall@10** indica si el título correcto está entre los 10 mostrados; **MRR** mide en qué posición aparece; **nDCG@1000** es la métrica oficial del track. Entre corchetes, el intervalo del 95 % por bootstrap sobre las 150 consultas.

**Prueba (`test`, 150 consultas), evaluada una sola vez:**

| Método | Recall@10 | MRR | nDCG@10 | nDCG@1000 |
|---|---|---|---|---|
| BM25 (línea base) | 0,160 [0,107; 0,220] | 0,099 [0,060; 0,142] | 0,109 [0,068; 0,155] | 0,161 [0,121; 0,205] |
| BGE-M3 | 0,127 [0,073; 0,180] | 0,056 [0,030; 0,088] | 0,070 [0,039; 0,105] | 0,120 [0,089; 0,154] |
| **BM25 + BGE-M3 (RRF)** | **0,227** [0,160; 0,293] | **0,129** [0,084; 0,178] | **0,148** [0,101; 0,199] | **0,202** [0,157; 0,250] |

**Desarrollo (`dev`, 150 consultas), con la configuración inicial y sin ajustar nada:**

| Método | Recall@10 | MRR | nDCG@10 | nDCG@1000 |
|---|---|---|---|---|
| BM25 (línea base) | 0,133 [0,080; 0,193] | 0,097 [0,058; 0,142] | 0,102 [0,060; 0,148] | 0,157 [0,117; 0,202] |
| BGE-M3 | 0,133 [0,080; 0,193] | 0,073 [0,040; 0,110] | 0,083 [0,046; 0,122] | 0,135 [0,100; 0,174] |
| **BM25 + BGE-M3 (RRF)** | **0,193** [0,133; 0,260] | **0,153** [0,102; 0,208] | **0,157** [0,105; 0,214] | **0,219** [0,169; 0,272] |

**Comparaciones:**

- **RRF es la mejor combinación.** En `test` ubica la película entre los 10 primeros en 34 de 150 consultas (22,7 %), frente a 24 de BM25 y 19 de BGE-M3. Frente a BM25, Recall@10 mejora +0,067 [+0,020; +0,113] y nDCG@1000 +0,041 [+0,010; +0,072]. En MRR la diferencia (+0,031 [−0,006; +0,069]) incluye el 0. Frente a BGE-M3 todos los intervalos excluyen el 0.
- **BGE-M3 solo no supera a BM25.** En `test` queda por debajo (por ejemplo nDCG@1000 −0,041 [−0,082; +0,001]); en `dev` empatan (ambos aciertan 20 de 150 en el top 10). Con 150 consultas la diferencia es sugerente pero no concluyente.
- **Los métodos se complementan.** En `test`, 9 consultas las resuelven ambos en el top 10, 15 solo BM25, 10 solo BGE-M3 y 116 ninguno.
- **La tarea es difícil.** La respuesta no aparece ni entre las 1.000 primeras en 75 consultas con BM25, 76 con BGE-M3 y 60 con RRF; en 51 de 150 ningún método la encuentra.

El informe también reporta el conjunto de entrenamiento (Recall@10: BM25 0,153, BGE-M3 0,100, RRF 0,207) y el experimento de usar solo el texto del post como consulta, que empeoró un poco en `dev` sin diferencia distinguible del azar. Esos resultados no se versionan en `results/`: se regeneran con la sección 6 del notebook (escribe en `results_exp/`).

**Español (exploratorio, 30 consultas de `dev`, el corpus sigue en inglés):**

| Método | Idioma | Recall@10 | Recall@1000 | nDCG@1000 | Consultas en el top 10 |
|---|---|---|---|---|---|
| BM25 | inglés | 0,100 | 0,367 | 0,115 | 3 de 30 |
| BM25 | español | 0,000 | 0,000 | 0,000 | 0 de 30 |
| BGE-M3 | inglés | 0,100 | 0,200 | 0,049 | 3 de 30 |
| BGE-M3 | español | 0,033 | 0,233 | 0,039 | 1 de 30 |
| RRF | inglés | 0,133 | 0,333 | 0,117 | 4 de 30 |
| RRF | español | 0,000 | 0,167 | 0,026 | 0 de 30 |

BM25 no sirve para consultar en español sobre un corpus en inglés, porque casi no comparten palabras. BGE-M3 sí funciona entre idiomas, con pérdida. RRF empeora porque combina con un BM25 que no aporta nada. Son 30 consultas con traducciones de una sola persona: muestra dónde falla el sistema, no una medida precisa.

### Ejemplo real de entrada y salida

Consulta 539 del conjunto `test`, tomada de [`results/predictions_rrf_test.csv`](results/predictions_rrf_test.csv):

**Entrada** (título y texto del post original del foro):

> Sixties era movie – an Old Lady's cat inherits her fortune
> When an old lady dies, the cat inherits everything. The family and the servants all try to kill the cat. In the end, the cat kills them all!

**Salida** (RRF, top 10):

| # | Título propuesto |
|---|---|
| 1 | **The Shadow of the Cat** ✅ |
| 2 | Aunt Clara (film) |
| 3 | Seven Deaths in the Cat's Eye |
| 4 | Top Cat and the Beverly Hills Cats |
| 5 | The Black Cat (1941 film) |
| 6 | The Long, the Short, the Cat |
| 7 | Ghost-Cat Wall of Hatred |
| 8 | The Horror of It All |
| 9 | The Red Queen Kills Seven Times |
| 10 | Lady Luck (1936 film) |

La película correcta es *The Shadow of the Cat*, que RRF ubica en la posición 1. Por separado, BM25 la ubicaba tercera y BGE-M3 séptima (ver `results/cases_test.csv`).

El sistema también falla: en la consulta 519 la película correcta (*Vinyan*) queda fuera del top 1000. Las 150 consultas de `test` están en el mismo CSV, con su posición correcta.

### Archivos de `results/`

| Archivo | Contenido |
|---|---|
| `summary_<método>_<split>.json` | Métricas promedio de cada método |
| `per_query_<método>_<split>.csv` | Métricas y posición de la respuesta correcta, por consulta |
| `analysis_<split>.json` / `.md` | Intervalos de confianza, diferencias pareadas, solapamiento y terciles de largo |
| `cases_<split>.csv` | Texto de cada consulta, título correcto y posición de cada método |
| `predictions_rrf_<split>.csv` | Los 10 títulos propuestos por consulta, para abrir en Excel o Google Sheets |
| `es/` | Consultas traducidas y resultados en español |

---

## 4. Uso en la situación real

### Cómo se imagina el sistema

- **Información que recibe:** la descripción que escribe la persona, en el idioma que use (título opcional y texto libre).
- **Qué produce:** una lista ordenada de 10 candidatas. Hoy la salida es el título de cada página de Wikipedia; mostrar el enlace a la página sería un paso de integración, porque el sistema ya trabaja con el identificador de cada página.
- **Decisión que habilita:** reconocer cuál es la película buscada y decidir verla, recomendarla o seguir buscando.

### Qué debe revisar una persona

Toda la lista. El sistema no garantiza que el título esté entre los 10 y no avisa cuándo duda, así que no debe presentarse como una identificación segura sino como una lista de candidatas. En `test`, solo 34 de 150 consultas (22,7 %) tienen la respuesta correcta en el top 10.

### Limitaciones y precauciones

- **Idioma.** La evaluación formal es en inglés. El español se midió solo con 30 consultas traducidas y funciona mal con la fusión actual: para consultas en español convendría usar solo el modelo denso o traducir la consulta al inglés antes de usar BM25. No se probó ninguna de las dos opciones. Otros idiomas no se evaluaron.
- **Pocas consultas.** 150 por conjunto: las diferencias pequeñas entre métodos pueden deberse al azar.
- **Consultas difíciles y sesgadas.** Vienen de un foro de personas que no lograron resolverlo por su cuenta, así que no representan una búsqueda típica y los resultados podrían ser mejores o peores con usuarios reales.
- **Sesgo de popularidad.** Solo hay obras con página en Wikipedia, y las más conocidas tienen más texto. Las películas de nicho o sin página quedan afuera.
- **El corpus incluye series y episodios.** Entre las propuestas pueden aparecer series, temporadas o episodios (por ejemplo "Person of Interest (season 5)"). El sistema no los filtra.
- **Truncado.** Solo se representan los primeros 512 tokens de cada página, así que los detalles de trama más allá de ese punto no se ven.
- **Catálogo congelado.** El corpus es una foto de Wikipedia; habría que mantenerlo actualizado.
- **Recuerdos erróneos.** A veces el dato recordado es incorrecto (década, idioma, actores), y el sistema no puede corregirlo.

**Qué faltaría para usarlo en la realidad:** validarlo con usuarios y no solo con consultas de un foro, evaluarlo en más idiomas, incluir películas sin página en Wikipedia y medir el tiempo de respuesta.

---

## Licencias y atribución

- Datos del track: CC BY 4.0 (Zenodo, registro 11104912).
- Texto del corpus: Wikipedia, CC BY-SA 4.0 y, en la mayoría de los textos, GFDL.
- Modelo [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3): licencia MIT.
- Las consultas de `results/` y `results/es/` son posts del foro "I Remember This Movie" incluidos en el dataset del track.

## Referencias

- Arguello, J., Bhargav, S., Diaz, F., Kanoulas, E. y Mitra, B. (2023). *Overview of the TREC 2023 Tip-of-the-Tongue Track*.
- Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D. y Liu, Z. (2024). *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*. arXiv:2402.03216.
- Robertson, S. y Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333-389.
- Cormack, G. V., Clarke, C. L. A. y Büttcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR 2009, pp. 758-759.
