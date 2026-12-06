# Generated tables

Model: `llama-3.1-8b-instruct-4bit`. Gate threshold from dev: 0.46.

| Configuration | Correct | Answered | Precision | Abstains (unans.) | Quote validity | Cites gold | Tokens in | Median s |
|---|---|---|---|---|---|---|---|---|
| closed book | 0.47 | 0.97 | 0.33 | 0.07 | n/a | n/a | 98 | 1.9 |
| fixed k5 | 0.80 | 0.97 | 0.80 | 0.93 | 1.00 | 0.79 | 1438 | 7.1 |
| fixed k5 + quotes | 0.80 | 0.97 | 0.80 | 0.93 | 1.00 | 0.79 | 1438 | 7.1 |
| structured k5 | 0.83 | 0.93 | 0.86 | 0.93 | 0.98 | 0.82 | 1144 | 5.7 |
| structured k5 + quotes | 0.83 | 0.93 | 0.86 | 0.93 | 0.98 | 0.82 | 1144 | 5.7 |
| structured k5 + quotes + gate | 0.83 | 0.93 | 0.86 | 0.93 | 0.98 | 0.82 | 1058 | 5.7 |
| structured k10 + quotes | 0.87 | 0.93 | 0.93 | 1.00 | 1.00 | 0.82 | 2018 | 9.6 |
| structured k10 + quotes + gate | 0.87 | 0.93 | 0.93 | 1.00 | 1.00 | 0.82 | 1874 | 9.6 |

| Chunking | Retrieval | R@1 | R@3 | R@5 | R@10 | MRR@10 | R@3000 chars |
|---|---|---|---|---|---|---|---|
| fixed | dense | 0.40 | 0.73 | 0.80 | 0.97 | 0.58 | 0.73 |
| fixed | bm25 | 0.40 | 0.70 | 0.93 | 0.97 | 0.59 | 0.70 |
| fixed | hybrid | 0.53 | 0.73 | 0.87 | 1.00 | 0.68 | 0.73 |
| structured | dense | 0.60 | 0.70 | 0.77 | 0.93 | 0.68 | 0.70 |
| structured | bm25 | 0.63 | 0.80 | 0.83 | 0.93 | 0.72 | 0.80 |
| structured | hybrid | 0.60 | 0.83 | 0.90 | 0.93 | 0.72 | 0.83 |
| contextual | dense | 0.53 | 0.70 | 0.77 | 0.87 | 0.63 | 0.70 |
| contextual | bm25 | 0.60 | 0.80 | 0.83 | 0.93 | 0.70 | 0.83 |
| contextual | hybrid | 0.67 | 0.77 | 0.83 | 0.90 | 0.74 | 0.80 |
