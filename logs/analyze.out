Test nRMSE per task and arm (median over 10 seeds; lower is better)

| Task | esn | desn | gru |
|---|---|---|---|
| rossler | 0.0139 (s 0.0009; 6.4 s) | 0.0047 (s 0.0006; 0.6 s) | 0.0014 (s 0.0003; 5.6 s) |
| henon | 0.0045 (s 0.0005; 6.6 s) | 0.0033 (s 0.0005; 4.1 s) | 0.0067 (s 0.0006; 6.2 s) |
| mso8 | 0.6833 (s 0.0229; 7.4 s) | 0.4815 (s 0.0779; 3.3 s) | 0.0342 (s 0.1021; 6.0 s) |

Ratio of test nRMSE, treatment / baseline (geometric; Holm over the 3 desn_vs_gru comparisons; desn_vs_esn uncorrected; TOST margin ±10%)

| Pair | Task | median nRMSE (treat / base) | trained params (treat / base) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|---|---|
| desn_vs_gru | rossler | 0.0047 / 0.0014 | 301 / 13313 | 3.28 [2.88, 3.74] | +8.50 | 0.0000 | 1.0000 | baseline better |
| desn_vs_gru | henon | 0.0033 / 0.0067 | 301 / 12929 | 0.49 [0.44, 0.55] | -5.92 | 0.0000 | 1.0000 | treatment better |
| desn_vs_gru | mso8 | 0.4815 / 0.0342 | 301 / 12929 | 10.77 [6.29, 18.45] | +4.41 | 0.0000 | 1.0000 | baseline better |
| desn_vs_esn | rossler | 0.0047 / 0.0139 | 301 / 301 | 0.35 [0.31, 0.38] | -10.40 | 0.0000 | 1.0000 | treatment better (uncorrected) |
| desn_vs_esn | henon | 0.0033 / 0.0045 | 301 / 301 | 0.70 [0.62, 0.79] | -2.82 | 0.0000 | 0.9998 | treatment better (uncorrected) |
| desn_vs_esn | mso8 | 0.4815 / 0.6833 | 301 / 301 | 0.69 [0.61, 0.78] | -3.07 | 0.0001 | 0.9998 | treatment better (uncorrected) |
