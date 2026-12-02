150 consultas, intervalo del 95 % por bootstrap (10000 remuestreos, semilla 0).

| Método | Recall@10 | MRR | nDCG@10 | nDCG@1000 |
|---|---|---|---|---|
| bm25 | 0.160 [0.107; 0.220] | 0.099 [0.060; 0.142] | 0.109 [0.068; 0.155] | 0.161 [0.121; 0.205] |
| dense | 0.127 [0.073; 0.180] | 0.056 [0.030; 0.088] | 0.070 [0.039; 0.105] | 0.120 [0.089; 0.154] |
| rrf | 0.227 [0.160; 0.293] | 0.129 [0.084; 0.178] | 0.148 [0.101; 0.199] | 0.202 [0.157; 0.250] |

Diferencias pareadas (media y intervalo; si el intervalo incluye 0 no se puede descartar el azar):

| Comparación | Recall@10 | MRR | nDCG@10 | nDCG@1000 |
|---|---|---|---|---|
| dense - bm25 | -0.033 [-0.100; +0.033] | -0.042 [-0.086; +0.000] | -0.039 [-0.085; +0.007] | -0.041 [-0.082; +0.001] |
| rrf - bm25 | +0.067 [+0.020; +0.113] | +0.031 [-0.006; +0.069] | +0.040 [+0.004; +0.077] | +0.041 [+0.010; +0.072] |
| rrf - dense | +0.100 [+0.053; +0.153] | +0.073 [+0.036; +0.111] | +0.078 [+0.044; +0.116] | +0.081 [+0.051; +0.115] |

Respuesta correcta en el top 10 y fuera del top 1000:

- bm25: 24 en el top 10; 75 fuera del top 1000
- dense: 19 en el top 10; 76 fuera del top 1000
- rrf: 34 en el top 10; 60 fuera del top 1000
- overlap bm25/dense: both 9, only_bm25 15, only_dense 10, neither 116
- overlap bm25/rrf: both 22, only_bm25 2, only_rrf 12, neither 114
- overlap dense/rrf: both 18, only_dense 1, only_rrf 16, neither 115

Por largo de consulta (terciles):

| Grupo | Caracteres | bm25 R@10 / MRR | dense R@10 / MRR | rrf R@10 / MRR |
|---|---|---|---|---|
| corto (n=50) | 164-533 | 0.200 / 0.122 | 0.200 / 0.114 | 0.300 / 0.190 |
| medio (n=50) | 541-785 | 0.140 / 0.072 | 0.080 / 0.022 | 0.200 / 0.090 |
| largo (n=50) | 787-2725 | 0.140 / 0.102 | 0.100 / 0.033 | 0.180 / 0.107 |
