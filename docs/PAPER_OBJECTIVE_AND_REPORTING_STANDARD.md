# HydroCast-LLM: primary publication objective and reporting contract

## Standing project objective
**The primary deliverable is a publishable, original HydroCast-LLM research manuscript**, with the scientific depth, empirical breadth, figure/table quality, and methodological transparency of Zhang et al., *A scalable and generic framework for city-wide traffic prediction with large language model*, *Nature Communications* (2026), DOI: 10.1038/s41467-026-73610-2.

A simulator or website is secondary, not a substitute for manuscript-ready experimental evidence. The traffic article is a benchmark for rigor and completeness, **not a writing template to copy verbatim**. All prose, visuals, tables, and analysis must be independently authored for river water-quality forecasting.

## Attribution and research integrity
- Acknowledge Zhang et al. in the Introduction **and in the Methods sections where their GPT-2 architecture, trend-enhancement/spatiotemporal encoding, or multi-stage/global-to-regional adaptation influenced HydroCast**. Do not portray inherited components as original.
- Explicitly document substantive modifications: weekly water-quality forecasting from 12 past weekly bins to one future observed-week target; observation-availability/release-time masking; water-specific constituent transforms; level-4 hydrological region grouping and held-out station/basin protections; as-of history filling; declared Haar denoising; adaptation subset and freeze policy.
- Distinguish the current independent implementation from an *exact* reproduction of the traffic model. Do not silently change active GPU experiments to manufacture novelty; new variants must be separately registered and labeled.
- Report positive, negative, and null findings. Never invent improvements, confidence intervals, figures, sample sizes or test outcomes. Development validation != held-out test.

## Main paper narrative (proposed, adapt to journal requirements)
1. Title and original abstract: question, dataset, method, evaluated evidence, limitations.
2. Introduction: sparse irregular water quality observations, forecasting needs, existing methods, traffic LLM proof of feasibility with citation, water-specific gaps, precise contributions.
3. Results: forecasting problem and dataset coverage; global S2, fine-tuned S1 and regional-only S3 comparison; classical/deep baselines; performance by constituent and hydrological region; error distributions and representative actual forecast traces; low-observation and domain-shift strata; ablations; runtime/scalability and compute efficiency; uncertainty/negative findings.
4. Discussion: when/why sharing and regional adaptation help or fail; physical plausibility, errors, limitations and generalization caveats.
5. Methods: source provenance and rights; cleaning/release-time ledger; eligible forecasting windows; frozen A1 temporal split and reserved groups; training-only imputation and normalization; architecture with attributed components; training/early-stopping/checkpoint selection; regional strategies; baseline training; exact metrics and evaluation target keys; statistical comparison; reproducibility and compute.
6. Data/code availability, acknowledgements, supplementary details and references.

## Required manuscript tables (no placeholders passed off as results)
- T1: data provenance and eligible per-constituent/per-region station-week counts, reporting lag/missingness, calendar and permissions.
- T2: frozen train/validation/test roles and leakage/availability gates.
- T3: model architecture and training hyperparameters, backbone revision, trainable/frozen parameter counts, seed and hardware.
- T4: matched S1/S2/S3 and classical baseline MAE/RMSE/MSE/skill by constituent.
- T5: region-level matched forecasts and changes from S2 and S3, including where S1 loses.
- T6: ablation outcomes, matched keys and compute budgets.
- T7: low-data and geographic-transfer strata with counts and uncertainty when supported.
- T8: runtime, accelerator/CPU hours, memory, checkpoint selection and inference latency.

## Required manuscript figures
- F1: original HydroCast workflow and availability-aware global-to-regional design (redraw, no copied traffic artwork).
- F2: observed constituent coverage/missingness and region heterogeneity (real records).
- F3: training/validation traces for all 3 seeds, stopping and best checkpoints.
- F4: matched model comparison by constituent/region with uncertainty where valid.
- F5: observed vs predicted station-week traces only from evaluation-eligible records.
- F6: S1 vs S2 vs S3 paired effects; display losses and wins.
- F7: domain-shift, sample-size sensitivity or ablation outcomes, only if measured.
- F8: end-to-end runtime, resources and scaling/throughput (measured).

## Baseline registry and campaign rule
Existing frozen A1 campaign already includes **persistence**, **training-station median**, pooled **Ridge (L2 linear)**, and pooled **Random Forest**. Preserve their trained checkpoints and validation predictions. Additional planned independent, registered comparisons: observed-history mean, ordinary least squares (OLS), **linear support vector regression**, pooled **ARIMA(1,0,0) using conditional least squares** (explicitly *not* full Box-Jenkins order search/MLE), and histogram gradient boosting. These match or extend classical families discussed in the reference; the traffic paper's main empirical benchmark primarily tests neural/LLM approaches. Do not claim its authors used all these classical methods in their main results table.

All new methods must fit exclusively on A1 authorized training records (<= 2014-12-31), predict the frozen A1 2015-2019 validation records, reuse the existing causal 26-feature representation where specified, and preserve untouched reserved/test targets. Register hyperparameters before looking at validation results; no validation-driven winner tuning. Join original and additional methods only on **identical station, panel, target-week and measured target keys**. Report raw-scale MAE, RMSE, MSE and persistence skill, plus applicable WMAPE. No declared conclusion until actual metrics exist.

## What counts as completed
Training success is not paper success. A scientifically complete run needs validated best checkpoints, S1/S2/S3 paired predictions, baselines, rigorous provenance, protected test authorization and evaluation (when permitted), negative results, publication figures/tables, and independently authored paper text. Software smoke tests and illustrative simulator outputs are never experimental evidence.
