# Early material identification in one-shot drilling of Al/CFRP stacks

Code for the early time-series classification (ETSC) study that identifies the material being drilled
(aluminum or CFRP) from short prefixes of the thrust force $F_z$, at the first contact with the stack
(event 1) and at the transition between layers (event 2).

Every script runs end to end from the repository root (`python src/<script>.py`) and resolves its
paths from its own location.

## Data availability

The raw thrust-force records (Kistler CSV, ~10 GB) were provided by IDEKO Research Center
and cannot be shared yet (will be available in the future). The event windows used by all models are included in this repository
as `events.npz` (~68 MB), stored with [Git LFS](https://git-lfs.com).
`contact_points.json` (detected instants and detection settings) is also included.

With `events.npz`, all models, tables and result figures can be reproduced (from
`src/threshold_rule.py` onwards). `src/preprocess/segmentation.py`, `src/build_events.py`,
`src/spectra_analysis.py` and `src/fig_derivative_snapshot.py` require the raw records and
are included for transparency.

### Getting `events.npz`

Install Git LFS once per machine before cloning:

```bash
git lfs install
git clone https://github.com/CFAA-EHU/bcam_drill-composites.git
```

If the repository was cloned without Git LFS, `events.npz` is a small file
(~130 bytes) instead of the data, and `np.load` fails. In that case run, from the
repository root:

```bash
git lfs install
git lfs pull
```

Check that the file is complete:

```bash
ls -lh events.npz         
sha256sum events.npz      # expected: <f204ffb29143d67a7e4ee081d024b99f270f89b268bb1bc1e4bbfe4a85b4326e>
```

## Pipeline

```
[requires the raw records (not included yet)]
data/raw (Kistler CSV)
 └─ src/preprocess/segmentation.py → data/preprocessed/segmentation.json
     └─ src/build_events.py        → contact_points.json, events.npz   (both included)
 src/spectra_analysis.py           → images/F0_spectra_tool2.svg
 src/fig_derivative_snapshot.py    → images/derivative.svg, images/snapshots.svg

[reproducible from the included events.npz]
events.npz
 ├─ src/threshold_rule.py  → results/results_thr_{develop,holdout}.npz
 ├─ src/linear_models.py   → results/results_lr_{develop,holdout}.npz
 ├─ src/TEASER.py          → results/results_teaser_{develop,holdout}.npz
 └─ src/miniRocket.py      → results/results_mr_{develop,holdout}.npz
     └─ src/merge_results.py   → results/results_all_{develop,holdout}.npz
         └─ src/results_tab_fig.py → results/tables/*.csv, images/F1–F3 (.svg)
 images/svg_to_pdf.sh      → images/pdf_output/*.pdf
```

## Run order

From the included `events.npz`:

```bash
python src/threshold_rule.py
python src/linear_models.py
python src/TEASER.py
python src/miniRocket.py
python src/merge_results.py
python src/results_tab_fig.py
bash images/svg_to_pdf.sh        # optional: requires inkscape
```

With access to the raw records (`data/raw`), the dataset and the remaining figures are built with:

```bash
python src/preprocess/segmentation.py data/raw
python src/build_events.py --overwrite
python src/spectra_analysis.py
python src/fig_derivative_snapshot.py
```

## Evaluation design (common to all models)

- **Events:** 200 ms windows (2000 samples at 10 kHz) from the detected instant $t^*$; 1216 events
  (608 holes × 2 events) from four tools (T2–T5).
- **Hold-out:** row positions 0 and 6 of every tool (304 events), set aside before any modelling and used
  only for the final evaluation.
- **Outer validation:** leave-one-tool-out (LOTO) on the development rows; each fold also predicts the
  hold-out rows of its excluded tool.
- **Inner validation:** `GroupKFold` by row position on the three training tools, used only to choose
  hyperparameters ($C$ of the ridge logistic regressions, margin $\delta$ of the threshold rule).
- **Early decisions:** 20 snapshots of 10 ms; decision when the same class is reached in 2 consecutive
  snapshots (irreversible), forced at 200 ms. Main rule: 95 % interval, $\tau = 0.95$.

## Scripts

### `src/helper.py`
Shared functions imported by the other scripts.
- **Data:** `get_features` (causal IIR filter bank: low-pass channel 0 and five band
  envelopes), `align_raw` (raw force aligned with the filter delay); constants `filt_pmts_`, `delays_`,
  `entry_material_` (first material of each tool) and `cuts_` (stable cutting zones).
- **Evaluation:** `hole_uid`, `stop_rule` (early decision from probabilities and their intervals),
  `teaser_decisions`, `event_outcomes`, `aggregate` (accuracy, mean decision time, harmonic mean HM,
  forced decisions), `boot_indices` / `boot_ci` (bootstrap over holes), `time_curves`,
  `per_hole_matrix`, `friedman`, `posthoc_wilcoxon` (Holm correction).


### `src/build_events.py`
Builds the dataset used by all models.
1. Loads $F_z$ for each tool, removes the sensor offset and applies the filter bank.
2. Detects the first contact $t^*_1$ and the material transition $t^*_2$.
3. Extracts the 200 ms windows of both events (raw force and filter bank), with labels and metadata, and
   marks the hold-out rows.

**Outputs:** `contact_points.json` (detected instants and detection settings), `events.npz`
(`raw`, `iir`, `y`, `tool`, `hole`, `ev`, `tstar`, `plate`, `row`, `row_uid`, `row_pos`,
`hole_in_row`, `reserved`).

### `src/threshold_rule.py`
Literature-style threshold rule evaluated as one more early classifier (baseline). Per snapshot, the
feature is the mean force of the prefix minus the force at $t^*$; aluminum is predicted above the 95th
percentile of CFRP plus a margin $\delta$, CFRP below the 5th percentile of aluminum minus $\delta$, and
the decision waits otherwise. The same thresholds are used for both events (the stacking order is unknown
in production). $\delta$ is the smallest value whose inner-CV error of the complete rule is at most 5 %.
Applied to the raw and the low-pass force. Deterministic; runs in seconds.

**Outputs:** `results/results_thr_{develop,holdout}.npz` (decision snapshot, class and forced flag per
event; thresholds, $\delta$ and inner errors per fold).

### `src/linear_models.py`
Prefix classifiers on sub-sampled features (per snapshot, 10 raw samples or 5 samples of each of the
6 filter-bank channels; cumulative).
- **Freq LR:** ridge logistic regression; $C$ by inner CV (log-loss) on
  $\{10^{-3}, 10^{-2}, \dots, 10^{3}\}$; 500 bootstrap refits over holes give the mean probability and
  the 2.5–97.5 % interval.
- **Bayes LR:** Laplace approximation of the posterior (Stan, `logit_dyn.stan`) with $N(0, 1)$ priors;
  500 draws give the posterior mean and the 95 % HDI. Stan seeds are fixed.

Requires CmdStan. **Outputs:** `results/results_lr_{develop,holdout}.npz`
(`freq_*` / `bayes_*` `_mean`, `_lo`, `_hi`, and the chosen `freq_*_C`).

### `src/TEASER.py`
TEASER (aeon) with the Freq LR classifier as its estimator (one fit per classification point,
same features and $C$ selection), to isolate the effect of the stopping rule. The one-class SVM is trained
on out-of-fold probabilities grouped by row position on the correct prefix. Decisions follow TEASER's own
rule.

**Outputs:** `results/results_teaser_{develop,holdout}.npz` (locked probability, decision snapshot,
forced flag and $C$ per snapshot and fold).

### `src/miniRocket.py`
MiniRocket (aeon) features of each prefix, fitted on the training tools only, followed by a ridge logistic
regression with $C$ by inner CV and 500 bootstrap refits over holes, as Freq LR. The 8 tasks
(representation × excluded tool) run in parallel (`N_JOBS`, at most the number of physical cores) and are
saved in `results/minirocket_tasks/`, so an interrupted run resumes from the unfinished tasks.

**Outputs:** `results/results_mr_{develop,holdout}.npz` (`mrocket_*` `_mean`, `_lo`, `_hi`, `_C`).

### `src/logit_dyn.stan`
Bayesian logistic regression with normal priors (scale `prior_sd`) on the coefficients and the intercept,
used by `linear_models.py`. The compiled executable is created by cmdstanpy and is not versioned.

### `src/merge_results.py`
Collects every `results/results_<script>_{develop,holdout}.npz`, checks that all files share the same
events and metadata, expands the threshold results to the full event set, checks that every model has
results exactly on its evaluation set and reports the $C$ values used.

**Outputs:** `results/results_all_develop.npz`, `results/results_all_holdout.npz`.

### `src/results_tab_fig.py`
Final evaluation from the merged files.
- **T1:** development metrics for every model, rule (interval / mean) and
  $\tau \in \{0.75, 0.90, 0.95, 0.99\}$.
- **T2:** hold-out metrics at $\tau = 0.95$ (interval rule; TEASER with its own rule) with 95 % bootstrap
  CIs over holes. **T2b:** threshold baseline (descriptive).
- **T3:** Friedman test per metric (accuracy, decision time, HM) over the 8 configurations, with
  Kendall's W. **T4:** 16 pre-specified paired Wilcoxon tests with Holm correction.
- **F1:** interval vs mean rule; **F2:** accuracy and coverage over time; **F3:** accuracy–time
  trade-off across $\tau$.

**Outputs:** `results/tables/*.csv`, `images/F1_holdout_rules.svg`, `images/F2_holdout_time.svg`,
`images/F3_holdout_tradeoff.svg`.

### `src/spectra_analysis.py`
Amplitude spectra of the force in the stable zone of each material for one tool (development rows), with
the pass bands of the filter bank. **Output:** `images/F0_spectra_tool2.svg`.

### `src/fig_derivative_snapshot.py`
Detection of both events for one hole (force, squared derivative, thresholds $\theta_1$, $\theta_2$ and stable zone), and
the 20 snapshots of both windows with a zoom on event 1.
**Outputs:** `images/derivative.svg`, `images/snapshots.svg`.

### `src/plot_format.py`
Matplotlib style shared by all figures.

## Environment
`env.yml` (conda). Versions used for the reported results: Python 3.12+, numpy 2.1.3, scikit-learn 1.6.1,
aeon 1.6.0, numba 0.61.2, cmdstanpy 1.3.0 with CmdStan 2.40.0, scipy, pandas, statsmodels, pywavelets,
matplotlib. Inkscape is only needed for the PDF conversion.

## Reproducibility

- All random steps are seeded: snapshot sampling positions, bootstrap replicates, MiniRocket kernels,
  Stan (optimization and Laplace draws), and TEASER.
- `build_events.py`, `threshold_rule.py` and the evaluation are deterministic.
