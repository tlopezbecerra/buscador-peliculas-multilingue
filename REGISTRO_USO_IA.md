# Registro de uso de IA

Base de la "declaración de uso de IA" del informe.

## Herramientas

- Claude (Anthropic), asistente de chat con búsqueda web, lectura de páginas y ejecución de código. Trabajó en un entorno sin acceso a los datos del trabajo: las corridas con datos reales las hice yo en Google Colab.

## Registro

| Tarea | Qué aportó la IA | Qué incorporé yo | Cómo lo verifiqué |
|---|---|---|---|
| Elegir tema | Propuso ideas, comparó alcance y riesgos | Descarté ideas, elegí el buscador de películas y definí el requisito multilingüe (consultas en cualquier idioma, sin series) | Contrasté con lo que pide la consigna |
| Validar datos | Búsqueda web sobre TREC ToT, TMDB y MovieLens (licencias, tamaño) | Decidí usar TREC ToT 2023 | Se contrastó con la guía del track y la página de Zenodo. Dos datos de la IA eran incorrectos y se corrigieron (ver abajo) |
| Propuesta breve | Redactó y luego reescribió la propuesta en primera persona | Revisé y envié el texto | El docente la aprobó y recomendó BGE-M3 |
| Código y pruebas | Escribió `src/` (carga de datos, BM25 con matrices ralas, métricas, embeddings, evaluación, análisis), las 23 pruebas, el script de descarga y el notebook de Colab | Corrí todo en Colab con los datos reales y le pasé los resultados | Las 23 pruebas pasan (métricas y BM25 contrastados con las fórmulas). Todo corrió en Colab sin errores y los números del informe salen de esas corridas. No revisé el código línea por línea |
| Verificar BGE-M3 | Leyó la ficha del modelo y la página del paper (idiomas, largo, licencia, autores) | Usé el modelo que recomendó el docente | Datos contrastados con la ficha oficial y con arXiv |
| Borrador del informe | Redactó las secciones y las referencias en un documento y cargó los resultados que le pasé | Decidí qué incluir y revisé el texto | Cada cifra sale de una corrida (`results/`). Las citas de BM25 y RRF se confirmaron en las páginas de la editorial y de ACM. Revisé cada afirmación contra las fuentes y los resultados antes de entregar |
| Análisis de resultados | Escribió `src/analyze.py` (intervalos bootstrap, diferencias pareadas, solapamiento, terciles de largo, casos para revisar) | Lo corrí en Colab sobre desarrollo y prueba | Las medias del script se comparan con los `summary_*.json` y coinciden. No revisé el script línea por línea |
| Análisis de errores | Leyó `cases_dev.csv` y `cases_test.csv`, eligió casos ilustrativos y contó series y menciones de año o actor | Generé los CSV en Colab | Los casos citados se pueden consultar en `results/cases_*.csv` |
| Consultas en español | Tradujo al español rioplatense 30 consultas elegidas al azar (semilla fija) y calculó la comparación con inglés sobre las mismas 30 | Corrí la evaluación en Colab | Leí las 30 traducciones y se entienden bien. Traducciones en `results/es/queries_es.csv`; resultados en `results/es/` |

## Correcciones a lo que dijo la IA

- La IA había puesto en el script un enlace de Zenodo (registro 11185090) tomado de un resumen automático. Al leer la página oficial del track se corrigió al registro 11104912 ("TREC-ToT 2023", CC BY 4.0). Moraleja: los enlaces y datos aportados por la IA se confirman en la fuente.
- La IA había dicho que los archivos de TREC incluían relevancias para el conjunto de prueba. La guía indica que `test.zip` no las trae; se resolvió al correr el código en Colab: `2023-qrels.txt` cubre las 150 consultas de prueba.
- El conteo del corpus era ambiguo (231.618 según la tabla de descargas, 231.852 según la descripción). El conteo real del archivo es 231.852 y se corrigió en el informe.

## Regla del trabajo

Ninguna cifra de resultados se escribe sin salir de una corrida del código sobre los datos de TREC.
