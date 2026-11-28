150 consultas, intervalo del 95 % por bootstrap (10000 remuestreos, semilla 0).

| Método | Recall@10 | MRR | nDCG@10 | nDCG@1000 |
|---|---|---|---|---|
| bm25 | 0.133 [0.080; 0.193] | 0.097 [0.058; 0.142] | 0.102 [0.060; 0.148] | 0.157 [0.117; 0.202] |
| dense | 0.133 [0.080; 0.193] | 0.073 [0.040; 0.110] | 0.083 [0.046; 0.122] | 0.135 [0.100; 0.174] |
| rrf | 0.193 [0.133; 0.260] | 0.153 [0.102; 0.208] | 0.157 [0.105; 0.214] | 0.219 [0.169; 0.272] |

Diferencias pareadas (media y intervalo; si el intervalo incluye 0 no se puede descartar el azar):

| Comparación | Recall@10 | MRR | nDCG@10 | nDCG@1000 |
|---|---|---|---|---|
| dense - bm25 | +0.000 [-0.060; +0.060] | -0.024 [-0.067; +0.016] | -0.019 [-0.064; +0.024] | -0.023 [-0.064; +0.016] |
| rrf - bm25 | +0.060 [+0.013; +0.107] | +0.055 [+0.015; +0.097] | +0.055 [+0.017; +0.096] | +0.062 [+0.028; +0.096] |
| rrf - dense | +0.060 [+0.013; +0.107] | +0.080 [+0.044; +0.120] | +0.075 [+0.039; +0.114] | +0.084 [+0.054; +0.118] |

Respuesta correcta en el top 10 y fuera del top 1000:

- bm25: 20 en el top 10; 74 fuera del top 1000
- dense: 20 en el top 10; 78 fuera del top 1000
- rrf: 29 en el top 10; 60 fuera del top 1000
- overlap bm25/dense: both 10, only_bm25 10, only_dense 10, neither 120
- overlap bm25/rrf: both 18, only_bm25 2, only_rrf 11, neither 119
- overlap dense/rrf: both 18, only_dense 2, only_rrf 11, neither 119

Por largo de consulta (terciles):

| Grupo | Caracteres | bm25 R@10 / MRR | dense R@10 / MRR | rrf R@10 / MRR |
|---|---|---|---|---|
| corto (n=50) | 72-497 | 0.120 / 0.080 | 0.100 / 0.057 | 0.180 / 0.113 |
| medio (n=50) | 520-732 | 0.140 / 0.107 | 0.140 / 0.085 | 0.200 / 0.163 |
| largo (n=50) | 736-2848 | 0.140 / 0.105 | 0.160 / 0.076 | 0.200 / 0.182 |
