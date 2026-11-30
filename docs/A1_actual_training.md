# Amendment A1 and actual classical-model training

## Why the amendment is necessary

User-reported diagnostic job 3129344 completed in ten seconds. There were no unknown-fold, unknown-component or missing-main-basin seeds. Explicit fold 4 contained 26,180 stations and 826,528 candidate cells. Adding location/reach and legacy-component connections did not enlarge that reservation. Adding MAIN_BAS retained 3,974,090 nonreserved candidates across 63,378 stations. Adding region-only connections then left just 122,014 nonreserved candidates. The earlier hypothesis about unknown metadata causing the expansion was not supported.

The previous script conflated two questions: forecasting later measurements in represented regions and transfer to unseen, hydrologically independent regions. A Pfaf4 panel is a modeling container; sharing that label is not an additional hydrological connectivity proof.

## One explicit correction, not a split search

- Retain explicit fold-4 reservations, unknown-seed safeguards, exact-coordinate, LINKNO, merged_LINKNO, legacy-strict-component and MAIN_BAS closure.
- Remove only the region-only connectivity edge. Recompute the complete retained graph, not just a direct fold filter. Reproduce the diagnostic's `plus_main_basin` count and component structure exactly. Never use reserved nodes as context features or in normalization.
- Use all eligible early history through 2014-12-31 for fitting, 2015-2019 for development validation, and 2020 onward as unscored development queries. Purge weekly bins crossing boundaries and labels not available by each fitting/selection boundary.
- Regional adaptation is registered as full weeks within 2010-2014, intentionally a subset of global training. This campaign does NOT yet perform regional adaptation.
- Retain station/panel support thresholds, units, source allowlist, exact-value policy, reporting delay and 256-node tiling. Refit transforms on the revised training period only; old transforms must not be reused.
- All resulting query evaluations remain developmental. Sharing a coarse region can now occur across reservation boundaries; no whole-region independence claim is authorized. Record-level duplicate discovery and exposure auditing remain incomplete. No source permissions or formal gates are automatically approved.

This is a documented water-domain protocol amendment, NOT an exact reproduction of the traffic paper's data fractions. Existing v1 outputs are preserved as an audit trail. No raw archive rescan is needed.

## This submission trains models, not just metadata

`hpc/80_a1_classical_training.sbatch` performs all of the following within a compute allocation:

1. Download two pinned, checksum-verified source files (no Git executable or package installation).
2. Verify sklearn/scipy/joblib are installed in the existing ML environment.
3. Build the amended roles, nodes and training-only transforms in a new sibling results directory.
4. Materialize every eligible training and validation row, not a pilot fraction. Only station-history features are included: twelve weekly lags, twelve observed masks, observed-bin fraction and newest-observation age. Carry forward at most two original missing bins, then use the training station median. Use the training panel min-max scale, without clipping future values. With the registered seven-day reporting lag, the last history bin is unavailable; the as-of reader preserves that fact.
5. For each constituent with training and validation support, fit pooled-across-regions ridge regression (alpha=1, lsqr) and random forest (100 trees, max_depth=12, min_samples_leaf=10, max_features=1.0, bootstrap with no pre-thinning, seed=42). Two constituents run concurrently, eight threads each.
6. Save actual joblib checkpoints and verify reload/prediction replay. Evaluate on the same validation rows with persistence and training-station-median references. Report original-unit MAE/RMSE, MSE skill, and WMAPE only where meaningful (not temperature or pH). Save constituent and panel metrics plus aligned validation predictions. Do not combine raw-unit errors across constituents.

The expected maximum is twenty trained models if all ten constituents have support. Insufficient-support constituents are explicitly reported, not fabricated or silently omitted. No hyperparameter sweep, no conditional retraining until a model wins, no test scoring, no query targets materialized. This is a single-seed baseline campaign; three-seed neural comparisons remain separate.

## Scope of the models

These are station-history classical baselines, not the traffic model's regional-network encoder. They do not include the raw/trend wavelet module, GPT-2, LoRA, Qwen or neural S1/S2/S3. `llm_trained` and `regional_finetuning_performed` remain false. The successful completion of this campaign must not be represented as completion of the LLM study.

Next implementation milestone: the reference-aligned raw/trend and convolution-GRU GPT-2 encoder, global training and attention-frozen regional adaptation on the same frozen eligible data roles. No further standalone reservation diagnostic is required by this campaign.

## Execution and outputs

Allocation: one `longq` node, 16 CPUs, 64 GiB, 24-hour scheduling ceiling (not a duration estimate). The login host only submits the batch script and reads status/logs. All Python execution, preprocessing, hashing, training and scoring happen on compute nodes.

Run directory: `results/reference_training_a1_<jobid>`.
Contract directory: `results/reference_contract_a1_<jobid>`.

Useful markers: `BASELINE_DATASET_COMPLETE`, `MODEL_TRAINING_START`, `MODEL_TRAINING_COMPLETE`, `CONSTITUENT_FINISHED`, `ACTUAL_BASELINE_TRAINING_COMPLETE`, `TRAINING_CAMPAIGN_COMPLETE`.

Outputs include `features/`, `models/<constituent>/*.joblib`, `models/<constituent>/validation_predictions.npz`, and `report/validation_metrics.csv`. Existing datasets, results and shared latest-run files are never overwritten.
