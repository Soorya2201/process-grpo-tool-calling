| Arm | seeds | non_live_ast | live_ast | ast_mean | acc/irrelevance | acc/live_irrelevance | task_success |
|---|---|---:|---:|---:|---:|---:|---:|
| Base model (no RL) | 1 | 67.2 | 57.9 | 62.6 | 67.5 | 74.0 | 43.8 |
| GRPO, binary reward (Tool-N1 recipe) | 3 | 66.0 ± 9.6 | 53.9 ± 10.7 | 59.9 ± 10.1 | 86.0 ± 4.5 | 84.1 ± 8.2 | 51.9 ± 3.5 |
| GRPO, process reward (scalar) | 3 | 68.3 ± 8.9 | 56.6 ± 7.3 | 62.4 ± 8.0 | 83.2 ± 8.3 | 80.2 ± 6.2 | 54.7 ± 0.5 |
| Process-GRPO (process reward + token-level advantages) | 3 | 70.7 ± 7.4 | 59.6 ± 6.1 | 65.2 ± 6.7 | 84.0 ± 5.3 | 78.2 ± 9.4 | 55.0 ± 1.4 |

| Arm | irrelevance | live_irrelevance | live_multiple | live_parallel | live_parallel_multiple | live_relevance | live_simple | multiple | parallel | parallel_multiple | simple_java | simple_javascript | simple_python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 67.5 | 74.0 | 55.9 | 50.0 | 62.5 | 81.2 | 65.9 | 83.0 | 63.0 | 69.5 | 38.0 | 38.0 | 84.5 |
| binary_grpo | 86.0 ± 4.5 | 84.1 ± 8.2 | 52.9 ± 9.6 | 39.6 ± 21.9 | 36.1 ± 8.7 | 72.9 ± 15.7 | 60.5 ± 14.9 | 81.7 ± 5.8 | 61.3 ± 11.7 | 65.0 ± 7.9 | 42.7 ± 13.0 | 44.7 ± 21.0 | 80.1 ± 8.5 |
| process_scalar | 83.2 ± 8.3 | 80.2 ± 6.2 | 55.0 ± 6.2 | 52.1 ± 13.0 | 48.6 ± 6.4 | 83.3 ± 3.6 | 64.0 ± 11.4 | 83.2 ± 6.0 | 66.7 ± 10.3 | 65.5 ± 8.4 | 48.0 ± 10.0 | 44.7 ± 15.0 | 81.3 ± 8.3 |
| process_grpo | 84.0 ± 5.3 | 78.2 ± 9.4 | 57.7 ± 5.0 | 54.2 ± 15.7 | 44.4 ± 10.5 | 79.2 ± 3.6 | 69.1 ± 9.6 | 86.2 ± 2.3 | 67.8 ± 10.5 | 67.7 ± 6.3 | 50.0 ± 13.1 | 50.0 ± 14.4 | 83.4 ± 6.1 |

Differences on the BFCL leaderboard metrics (points). 95% CI and P(diff <= 0) from a hierarchical bootstrap (10,000 draws) that resamples training seeds (paired by seed) and BFCL entries within each category; 'per seed' lists the seed-paired differences.

| Comparison | metric | difference | 95% CI | P(diff <= 0) | per seed |
|---|---|---:|---|---:|---|
| process_grpo - binary_grpo | non_live_ast | +4.75 | [+0.46, +8.44] | 0.0166 | +7.3, +0.3, +6.7 |
| process_grpo - binary_grpo | live_ast | +5.72 | [+1.65, +10.36] | 0.0007 | +10.9, +1.6, +4.7 |
| process_grpo - binary_grpo | ast_mean | +5.24 | [+1.10, +8.99] | 0.0036 | +9.1, +0.9, +5.7 |
| process_grpo - binary_grpo | irrelevance | -3.93 | [-10.50, +3.50] | 0.8521 | -4.7, +3.8, -11.0 |
| process_scalar - binary_grpo | non_live_ast | +2.38 | [-3.29, +7.10] | 0.2070 | +3.8, -3.6, +7.0 |
| process_scalar - binary_grpo | live_ast | +2.64 | [-2.29, +6.69] | 0.1519 | +6.6, -2.6, +3.9 |
| process_scalar - binary_grpo | ast_mean | +2.51 | [-2.89, +6.09] | 0.2008 | +5.2, -3.1, +5.4 |
| process_scalar - binary_grpo | irrelevance | -3.35 | [-5.44, -1.47] | 0.9999 | -2.5, -2.4, -5.1 |
| process_grpo - process_scalar | non_live_ast | +2.37 | [-0.22, +4.98] | 0.0339 | +3.5, +3.9, -0.2 |
| process_grpo - process_scalar | live_ast | +3.08 | [+0.84, +5.26] | 0.0052 | +4.3, +4.2, +0.7 |
| process_grpo - process_scalar | ast_mean | +2.73 | [+0.47, +4.77] | 0.0109 | +3.9, +4.0, +0.3 |
| process_grpo - process_scalar | irrelevance | -0.58 | [-5.75, +5.89] | 0.6169 | -2.1, +6.2, -5.8 |
| process_grpo - base | non_live_ast | +3.45 | [-4.38, +9.73] | 0.1934 | -4.9, +6.2, +9.1 |
| process_grpo - base | live_ast | +1.75 | [-4.74, +6.64] | 0.2636 | -5.3, +5.4, +5.1 |
| process_grpo - base | ast_mean | +2.60 | [-4.61, +7.66] | 0.2391 | -5.1, +5.8, +7.1 |
| process_grpo - base | irrelevance | +10.36 | [+2.97, +16.86] | 0.0022 | +16.4, +12.4, +2.3 |
| binary_grpo - base | non_live_ast | -1.30 | [-11.50, +6.33] | 0.6288 | -12.1, +5.9, +2.3 |
| binary_grpo - base | live_ast | -3.97 | [-15.47, +4.00] | 0.7228 | -16.1, +3.8, +0.4 |
| binary_grpo - base | ast_mean | -2.64 | [-13.58, +4.91] | 0.7051 | -14.1, +4.8, +1.4 |
| binary_grpo - base | irrelevance | +14.29 | [+8.38, +20.77] | 0.0000 | +21.1, +8.6, +13.2 |
