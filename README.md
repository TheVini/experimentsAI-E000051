# E000051 — Deep reservoir against a trained GRU on three sequence tasks not used in E000018 (Rossler, Henon, MSO8)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000051 |
| Techniques | deep echo state network, GRU, ridge readout, Rossler system, Henon map, multiple superimposed oscillators, independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered replication-style extension with the protocol of E000018-r2 unchanged and three new tasks of different type: all three desn / gru comparisons are clear differences (ratios 3.28, 0.49 and 10.77, Holm p < 0.0001, 10 seeds each on a new generated sequence), so the verdicts do not depend on one lucky sequence; The comparison shows task dependence in both directions with one design: the reservoir is better on Henon (half the error) while the GRU is better on Rossler (3.3 times lower error) and MSO8 (10.8 times lower); the written expectations were right on 1 of 3 tasks, which limits how much a task-type argument can be trusted; Small and fast: 0 of 90 final runs and 0 of 108 tuning trials diverged, the whole experiment took 16 minutes of wall time, and the reservoir arms need 301 trained parameters against about 13 000 for the GRU and 0.6 to 4 s of training time against 5.6 to 6.2 s / − Three synthetic tasks, one reservoir size (300 units), one GRU size (hidden 64, 1 500 steps), univariate or low-dimensional inputs; real data and longer or larger models could reverse the ordering; The reservoir's MSO8 result looks under-tuned: best validation nRMSE 0.58 and median 0.88 over 12 trials, with winning ridge values (1.4e-9 to 4.8e-9) close to the lower limit of the range for the deep reservoir on all three tasks; the 10.8-fold GRU advantage may shrink with a larger search; The GRU has about 43 times more trained parameters than a reservoir readout and tunes 3 hyperparameters against 4 or 5; for MSO8 one of ten GRU seeds is an outlier (0.357 against a median of 0.034) |
| Potential benefits | Shows that the choice between a reservoir and a trained GRU on a time-series task cannot be made from the task family alone: three tasks with similar chaotic or quasi-periodic character split two to one for the GRU and in the opposite direction from a written expectation |
| Processing time | 00:44:29 |
| Conclusion | H1 is supported: on all three tasks that were not in E000018 the deep echo state network and the trained GRU differ by far more than 10%, in task-dependent directions. The ratio of test nRMSE desn / gru is 3.28 on Rossler (95% CI [2.88, 3.74], Cohen's d +8.50; the GRU is better), 0.49 on Henon (CI [0.44, 0.55], d -5.92; the reservoir is better) and 10.77 on MSO8 (CI [6.29, 18.45], d +4.41; the GRU is better), Holm p < 0.0001 for all three (10 seeds per arm, each on a newly generated sequence; each arm tuned with 12 independent trials of 3 tuning seeds). The medians are 0.0047 against 0.0014 (Rossler), 0.0033 against 0.0067 (Henon) and 0.4815 against 0.0342 (MSO8). The task-dependent pattern of E000018-r2 (one task to the reservoir, the others to the GRU) therefore appears again, but the expectations written before the run were right on only 1 of 3 tasks (Rossler): the reservoir was expected to win on MSO8 and lose on Henon, and the opposite happened. Exploratory (uncorrected): the 3 x 100-unit reservoir beats the single 300-unit reservoir on all three tasks (ratios 0.35, 0.70, 0.69). The reservoir arms have 301 trained parameters against about 13 000 for the GRU. Caveats: the reservoir's best validation nRMSE on MSO8 is only 0.58 (median trial 0.88) and its winning ridge values lie at 1.4e-9 to 4.8e-9 against a lower limit of 1e-9, so the MSO8 result may reflect the 12-trial search rather than a limit of reservoirs. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | reservoir computing, recurrent networks |
| Relevance at conclusion | 2.35 |
| Relevance at last commit | 2.35 |
| DOI (Zenodo) | [10.5281/zenodo.25643991](https://doi.org/10.5281/zenodo.25643991) (all versions); v1.0.0: [10.5281/zenodo.25643992](https://doi.org/10.5281/zenodo.25643992) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000051](https://huggingface.co/datasets/Vigomba/experimentsAI-E000051) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.35 · ERS at last commit: 2.35 · Total processing time: 00:44:29 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; the three tasks ran in parallel, so the wall time was about 16 min) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `682421c` (pushed to `origin/exp/E000051` before the first tuning run).

## 1. Intention and hypothesis

E000018-r2 compared a 3-layer deep echo state network (`desn`) with a trained GRU on four synthetic tasks, with new data per seed, and found a task-dependent pattern (the reservoir better on Mackey-Glass, the GRU better on NARMA-10 and Lorenz, memory-30 uninformative). This experiment asks whether that task-dependence holds on tasks that were not in E000018: a smooth chaotic flow (Rossler), a polynomial chaotic map seen through one coordinate (Henon), and a quasi-periodic signal (eight superimposed sinusoids, MSO8). It uses the protocol of E000018-r2 unchanged (independent tuning draws, 3 tuning seeds, a new sequence per final seed), so the only change is the tasks.

- **Arms (3):** `esn` (single leaky reservoir of 300 tanh units, ridge readout), `desn` (three stacked leaky reservoirs of 100 units, ridge readout on all layers; treatment), `gru` (hidden 64, AdamW, 1 500 steps; baseline); exactly as in E000018-r2.
- **Tasks (fixed before the run, `src/tasks.py`):** `rossler` (a = 0.2, b = 0.2, c = 5.7, RK4 dt 0.02, sampled every 0.2 time units; input x, y, z; target x(t + 10 samples)); `henon` (x_{n+1} = 1 − 1.4 x_n² + 0.3 x_{n−1}; input x_n only; target x_{n+2}); `mso8` (eight sinusoids with frequencies 0.2 to 0.97 rad per step and random phases; target s(t + 20)). 10 000 steps; train / validation / test = 5 000 / 2 000 / 3 000; first 200 steps washout for the reservoirs.
- **Primary metric:** test nRMSE (RMSE over the standard deviation of the test target); 10 final seeds, each on a **newly generated sequence** (data seed 100 + seed; if that sequence is not finite, 500 + seed; decided now). For `mso8` a new sequence is a new set of phases (the process is deterministic).
- **Confirmatory family (Holm over 3, two-sided Welch on log nRMSE, TOST margin ±10% on the ratio):** `desn` / `gru` on `rossler`, on `henon` and on `mso8`. Rule: Holm-significant and |ln ratio| ≥ ln 1.10 → difference (the lower nRMSE wins); TOST significant → equivalent; otherwise inconclusive.
- **H1:** the ratio differs from 1 by at least 10% on at least one task. **H0:** all three are equivalent within ±10%. Two-sided.
- **Divergence is an outcome (defined before the run):** a run whose validation or test nRMSE is non-finite is "diverged" and scored 1.0 (the nRMSE of predicting the mean), as in E000018-r2; divergences are counted per arm and task.
- **Exploratory (no correction):** `desn` / `esn` on the three tasks; medians and ranges; trained parameters; seconds per run; tuning summaries.
- **Expectation written before the run, from E000018-r2 and the task types:** `mso8` (a sum of sinusoids, exactly predictable from a linear function of the recent past): `desn` much better than `gru` (ratio below 0.5). `rossler` (a smooth chaotic flow like Lorenz, where the GRU won): `gru` better or equivalent. `henon` (a polynomial map needing the previous value, like NARMA-10, where the GRU won): `gru` better. The agreement of the three verdicts with these expectations is reported as a count (descriptive).
- **Source of the question / literature (two real searches, 2026-12-25):** DeepESN against LSTM and GRU on polyphonic music (1812.11527); LSTM and GRU underperformed echo state networks and NVAR on chaotic series within the tested ranges (Shahi et al. 2022); backpropagation-trained gated RNNs against reservoirs on Lorenz-96 and Kuramoto-Sivashinsky (1910.05266); a 2026 tutorial review says the reported winner depends on tuning and that reservoirs are sensitive to hyperparameters. No search result benchmarked DeepESN against GRU on Rossler, Henon or MSO8 with an equalized tuning budget.

## 2. Methodology

### 2.1 Tasks and models
As described above; models, tuning ranges and the GRU training schedule are those of E000018-r2 (`src/models.py`, `configs/search_space.yaml`; the sampler seed is 20261251). Tuning uses fixed sequences (generator seeds 5, 6, 7); the final seeds use new sequences. The GRU is not matched in trained parameters (about 43 times more than the 301 of a reservoir readout) but in recurrent state size (64 against 300 units); this is stated asymmetry.

### 2.2 Tuning (equal budget, fixed before the first run)
12 random-search trials per (task, arm) with **independent** draws; every trial is run with 3 tuning seeds (1000–1002; initialization) on the tuning sequence and scored by the mean validation nRMSE; the winner has the lowest score. `esn`: ρ U[0.3, 1.4], input scale log-U[0.05, 2], leak log-U[0.1, 1], ridge log-U[1e-9, 0.1]; `desn`: the same four plus inter-layer scale log-U[0.1, 2]; `gru`: lr log-U[1e-3, 0.03], weight decay log-U[1e-6, 0.1], clip norm log-U[0.1, 10]. The arms tune 4, 5 and 3 hyperparameters (stated asymmetry). Final runs: seeds 0–9 with the best configuration per (task, arm).

### 2.3 Statistics
Log nRMSE per task and pair, Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm over the 3 confirmatory `desn` / `gru` comparisons, TOST margin ±ln 1.10.

### 2.4 Reproduce
```bash
cd experiments/E000051-reservoir-vs-gru-more-tasks
uv sync --frozen && bash scripts/reproduce.sh
```
No download.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB (GRU only; reservoirs run on CPU in float64); uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic for the GRU.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted; 0 of 90 final runs and 0 of 108 tuning trials diverged; the fallback data seed (500 + seed) was not needed for any final run.

### 3.1 Test nRMSE by task and arm (median over 10 seeds; s = standard deviation; mean seconds per run)

Test nRMSE per task and arm (median over 10 seeds; lower is better)

| Task | esn | desn | gru |
|---|---|---|---|
| rossler | 0.0139 (s 0.0009; 6.4 s) | 0.0047 (s 0.0006; 0.6 s) | 0.0014 (s 0.0003; 5.6 s) |
| henon | 0.0045 (s 0.0005; 6.6 s) | 0.0033 (s 0.0005; 4.1 s) | 0.0067 (s 0.0006; 6.2 s) |

### 3.2 Confirmatory comparisons (desn / gru; ratio below 1 = the reservoir is better)

| Pair | Task | median nRMSE (treat / base) | trained params (treat / base) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|---|---|
| desn_vs_gru | rossler | 0.0047 / 0.0014 | 301 / 13313 | 3.28 [2.88, 3.74] | +8.50 | 0.0000 | 1.0000 | baseline better |
| desn_vs_gru | henon | 0.0033 / 0.0067 | 301 / 12929 | 0.49 [0.44, 0.55] | -5.92 | 0.0000 | 1.0000 | treatment better |
| desn_vs_gru | mso8 | 0.4815 / 0.0342 | 301 / 12929 | 10.77 [6.29, 18.45] | +4.41 | 0.0000 | 1.0000 | baseline better |

**Reading by the pre-registered rule** (Holm-significant and |ln ratio| >= ln 1.10: difference, the lower nRMSE wins; TOST significant: equivalent; otherwise inconclusive): **all three comparisons are differences**: the GRU is better on Rossler (the reservoir's error is 3.28 times the GRU's) and on MSO8 (10.77 times), the reservoir is better on Henon (0.49 times the GRU's). H1 is supported. Against the expectations written before the run: Rossler agrees (GRU better or equivalent); MSO8 does not (the reservoir was expected to win, with a ratio below 0.5, and it is 10.77); Henon does not (the GRU was expected to win and the reservoir has half its error). The expectations were right on 1 of 3 tasks. The pattern of E000018-r2 (reservoir better on one task, GRU better on the others) is reproduced in form, with different tasks.

### 3.3 Exploratory comparisons (uncorrected)

| Pair | Task | median nRMSE (treat / base) | trained params (treat / base) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|---|---|
| desn_vs_esn | rossler | 0.0047 / 0.0139 | 301 / 301 | 0.35 [0.31, 0.38] | -10.40 | 0.0000 | 1.0000 | treatment better (uncorrected) |
| desn_vs_esn | henon | 0.0033 / 0.0045 | 301 / 301 | 0.70 [0.62, 0.79] | -2.82 | 0.0000 | 0.9998 | treatment better (uncorrected) |
| desn_vs_esn | mso8 | 0.4815 / 0.6833 | 301 / 301 | 0.69 [0.61, 0.78] | -3.07 | 0.0001 | 0.9998 | treatment better (uncorrected) |

#### Exploratory and unexpected findings
- The 3 x 100-unit deep reservoir has lower error than the single 300-unit reservoir on all three tasks (ratios 0.35, 0.70, 0.69); in E000018-r2 depth helped on 2 of 4 tasks.
- The MSO8 reservoir arms are weak in absolute terms (median nRMSE 0.48 for the deep and 0.68 for the single reservoir, against 0.034 for the GRU) although the signal is a sum of eight sinusoids that a linear function of a few recent values can predict; the best validation nRMSE of the deep reservoir over the 12 trials is 0.58 (median trial 0.88), so a 12-trial random search with the pre-set ranges may simply not find a good reservoir for this task. This is not tested here.
- Edge values of the tuned hyperparameters: the winning ridge of the deep reservoir is 1.4e-9 (Rossler), 1.8e-9 (Henon) and 4.8e-9 (MSO8) against a lower limit of 1e-9, and 1.7e-7 or 9.6e-8 for the single reservoir on Henon and MSO8; the optimum of the ridge may lie below the searched range.
- One GRU seed on MSO8 (seed 2) has nRMSE 0.357 while the other nine lie between 0.032 and 0.041; this outlier drives the GRU's standard deviation (0.102) and mean (0.067) but not its median (0.034).
- Training seconds per run: the deep reservoir 0.6 (Rossler), 4.1 (Henon), 3.3 (MSO8); the GRU 5.6, 6.2 and 6.0; the reservoir readout has 301 trained parameters, the GRU 13 313 (three inputs) or 12 929.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization and the generated sequence (a new sequence per seed, so there is no fixed split; the train, validation and test parts are consecutive segments of one sequence); for `mso8` the sequence differs only in its phases; intervals describe variation over initialization and over sequences of three synthetic processes only.
- **Tuning.** 12 trials per (task, arm) with independent draws, each scored on 3 tuning seeds, as long as the final run; the arms tune 4, 5 and 3 hyperparameters, and the GRU has about 43 times more trained parameters; tuning uses one fixed sequence per task, so a configuration can overfit that sequence; a winner at the edge of a range is reported.
- **Task choice.** The three tasks were chosen by the author before the run to differ in type (smooth chaotic flow, polynomial map, quasi-periodic signal); a different set could give a different count of agreements.
- **Metric floor.** `mso8` is exactly predictable by a linear function of the recent past, so nRMSE may approach numerical precision for one arm; ratios of very small errors are reported but are sensitive to the ridge floor.
- **Multiple comparisons.** Holm over the 3 confirmatory comparisons; `desn` / `esn` is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Three synthetic tasks, one reservoir size, one GRU size, no real data, no LSTM, no larger models.
- **Results-time caveats.** The deep reservoir's winning ridge sits near the lower limit of its range on all three tasks and its MSO8 search is weak (best validation nRMSE 0.58); one GRU seed on MSO8 is an outlier; the GRU is not matched in trained parameters; the written expectations failed on 2 of 3 tasks, so they are not evidence for a task-type rule.

### 3.5 Findings registered
- **F-152 (mixed):** desn / gru nRMSE ratio 3.28 (Rossler, GRU better), 0.49 (Henon, reservoir better), 10.77 (MSO8, GRU better); Holm p < 0.0001.
- **F-153 (negative):** the task-type expectations failed on 2 of 3 tasks; the reservoir's MSO8 search was weak (best validation 0.58) and its ridge is near the lower limit.
- **F-154 (positive):** exploratory: the 3 x 100-unit deep reservoir beats the single 300-unit reservoir on all three tasks (ratios 0.35, 0.70, 0.69).

## 4. Paper draft

**Abstract.** Reservoir computing and trained gated recurrent networks are often compared on a few benchmark series, and we found no study that equalizes the tuning budget on Rossler, Henon and eight-sinusoid (MSO8) prediction. We compare a 3 x 100-unit deep echo state network (ridge readout, 301 trained parameters) with a hidden-64 GRU on these three tasks, each arm tuned with 12 independent trials of 3 tuning seeds and run with 10 final seeds on newly generated sequences. The test nRMSE ratio desn / gru is 3.28 on Rossler (the GRU is better), 0.49 on Henon (the reservoir is better) and 10.77 on MSO8 (the GRU is better), Holm p < 0.0001 for all three, so the task-dependent pattern of an earlier experiment on four other tasks appears again; the written expectations matched the result on 1 of 3 tasks. The deep reservoir is better than a single reservoir of the same size on all three tasks (exploratory). The reservoir's MSO8 result may be limited by its 12-trial search. The setting is three synthetic tasks and one model size.

**Discussion.** Replicating the protocol of an earlier reservoir-against-GRU experiment on three new tasks gives a task-dependent result again, but not the one a task-type argument predicts. The reservoir wins on the Henon map, where the next value depends on the two previous inputs, and loses on the smooth chaotic Rossler flow and, by a large margin, on a sum of eight sinusoids. The MSO8 result needs care: the reservoir arms were tuned with 12 random trials, their best validation error is high and their ridge values sit near the lower limit of the range, so a broader search may close part of the gap. The deep reservoir is consistently better than the single reservoir of the same size.

**Conclusion.** On Rossler, Henon and MSO8 a 3 x 100-unit deep echo state network and a hidden-64 GRU differ by factors of 0.49 to 10.77 in directions that depend on the task and that written expectations did not predict; testing both families on the task at hand is safer than choosing by task type.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 2 and "combination not found in a documented literature search" = 3; the searches found no DeepESN against GRU benchmark on these tasks, but the models, tuning protocol and code are those of E000018-r2, so this is an extension to new tasks, scored 2.0; E: anchor 3 is |d| >= 0.5 and p < 0.05, anchor 4 needs |d| >= 1.2, p < 0.001, 10 seeds and 2+ datasets; the effects, p-values, seeds and number of tasks meet anchor 4, but all tasks are synthetic and the reservoir search is weak on MSO8, scored 3.5; A: "gain only in a narrow toy setting" = 1, scored 1.0; C: "active topic" = 3, with classical tasks, scored 2.5). Hand computation: 0.25·2.0 + 0.25·3.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.5 = 0.500 + 0.875 + 0.450 + 0.125 + 0.150 + 0.250 = 2.350. ERS = **2.35** (N 2.0, E 3.5, R 3.0, T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-25 searches (snippet-level) found DeepESN against gated RNNs on polyphonic music (1812.11527), gated RNNs against reservoirs on Lorenz-96 and Kuramoto-Sivashinsky (1910.05266) and a 2022 comparison on chaotic series without equalized tuning, and no benchmark of a deep echo state network against a GRU on Rossler, Henon or MSO8: known methods on new tasks with the protocol of E000018-r2, an extension rather than a new method. |
| E evidence | 3.5 | 10 seeds per cell, each on a newly generated sequence, 12 independent tuning trials of 3 seeds per arm; all three confirmatory comparisons are clear differences (ratios 3.28, 0.49, 10.77; d +8.50, -5.92, +4.41; Holm p < 0.0001) on three tasks, but all are synthetic, one reservoir size and one GRU size, with the reservoir's MSO8 search weak (best validation 0.58) and its ridge near the lower limit. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 682421c); one-command script; no download (synthetic data); 00:44:29 of summed run time (about 16 min wall, three tasks in parallel); no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison of two model families on three synthetic series; no application. |
| A applicability | 1.0 | Practical gain: guidance only in a narrow setting: the reservoir halves the GRU's error on Henon with 301 trained parameters against 12 929 and trains in 4 s against 6 s, while the GRU is 3.3 and 10.8 times more accurate on Rossler and MSO8, so no model family is usable by default for time series of this kind without testing both. |
| C timeliness | 2.5 | Reservoir computing against recurrent networks is an active research line (2026 benchmark critiques and a tutorial review in the searches), though these tasks are classical; neither a central nor a rising topic. |

Search queries: "deep echo state network versus GRU LSTM comparison Rossler Henon multiple superimposed oscillators prediction benchmark"; "reservoir computing versus gated recurrent networks chaotic time series forecasting fair comparison hyperparameter tuning budget".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000037 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.28 |
| E000038 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |
| E000040 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.60 |
| E000041 | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| **E000051 (this)** | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |

- WARN: R: sentence identical to E000037: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Comparison between DeepESNs and gated RNNs on multivariate time-series prediction (arXiv:1812.11527).
2. Shahi, Fenton, Cherry (2022), LSTM and GRU against echo state networks and NVAR on chaotic series (PubMed 35755176).
3. Vlachas et al. (2019), reservoir computing against gated RNNs on Lorenz-96 and Kuramoto-Sivashinsky (arXiv:1910.05266).
4. E000018-r2 (this repository), parent.
