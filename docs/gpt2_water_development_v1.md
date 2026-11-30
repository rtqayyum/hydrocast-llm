# GPT-2 water development campaign v1

## Purpose and evidence

The user-provided A1 report for preparation 3129345 / array 3129346 / report 3129347 records 20 fitted classical models, all ten constituents, 2,494,605 training target cells and 375,133 validation cells. No constituents were skipped. It records no LLM training, regional fine-tuning, final-test evaluation or development-query scoring. Keep these outputs unchanged.

This new campaign performs actual global and regional numerical GPT-2 training, not another reservation diagnostic. It reuses `reference_training_a1_parallel_3129345` and its existing A1 contract. No source, date, eligibility, station-selection, node-order, tile, region, holdout or normalization policy is refitted. The global loader must reproduce both total and per-constituent training/validation counts. Its final report joins neural and baseline predictions on the exact constituent, panel, station, target week, observed value and persistence value.

## Reference correspondence and explicit limits

This is a **development water adaptation, not an exact reproduction claim**. Architecture attribution: Zhang et al., *A scalable and generic framework for city-wide traffic prediction with large language model*, Nature Communications 17 (2026), DOI 10.1038/s41467-026-73610-2. Public code inspected at LLM-UTP/LLM-UTP revision `50a4f5b0e76d09c952a01f07390bf57c77b22a26`, particularly `model/LLM_UTP.py`, `main_run.py`, and `data/unified_dataset.py`.

Preserved components: raw/trend fusion, dilations 1/2/4, three GRU branches with hidden width 12, residual connections, RMS normalization, two numerical 384-dimensional projections concatenated into 768 dimensions, two active GPT-2 blocks, and a regression head. Tokens correspond to station positions; the GRU axis and direct block invocation follow the inspected public implementation. Geographic ordering is not a claimed river-routing graph. No tokenizer, text prompts, vocabulary embedding or positional embedding is added. The pretrained first two blocks come from `openai-community/gpt2`, immutable revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; published safetensors SHA-256 is `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.

Differences are deliberately visible:

1. The article specifies 64 convolution channels; current public source uses 32 in its fusion convolution. This implementation uses 64 in all convolutions, following the article.
2. Public model construction freezes non-MLP GPT parameters even for the joint-training constructor, whereas the article describes Stage 1 as training all LLM parameters. This implementation follows the article: all active parameters train globally; attention QKV/output projections alone are frozen for S1 regional adaptation. Layer norms and feedforward parameters remain trainable in S1.
3. Public source calls `F.softmax` without a dimension. This implementation explicitly uses the hidden-feature dimension and tests prediction independence from unrelated examples in the same batch. It does not emulate implicit batch-axis coupling.
4. Author-specific wavelet settings have NOT been verified. The implemented water-specific operator is a one-level orthonormal Haar transform of each available, filled 12-bin input window. Noise scale is median absolute detail / 0.6744897501960817, threshold is sigma * sqrt(2 log 12), with soft-thresholded detail reconstruction. No future window or whole-series wavelet operation is used. This is a registered implementation choice, not a claim about the authors' unpublished preprocessing.
5. Missing water labels require masked MSE. Missing input bins use the already-fitted A1 station median after a maximum two-bin forward carry from an actually observed bin. Normalization is the unchanged training-only A1 region/constituent min-max scale. Every node is training-selected; no protected node is included as context. Remainder batches are retained instead of dropping them.
6. Validation selection uses observed-cell-weighted normalized MSE. The ceiling is 1000 epochs and patience 100, as used in the inspected global training script; applying that ceiling to all neural arms is this implementation's fixed choice. The source scripts and article are not identical specifications.

Consequently manifests explicitly set `exact_reference_replication=false` and `author_wavelet_settings_verified=false`. Do not describe results as exact reproduction or close the methodology fidelity gap by renaming these flags. An author-verified trend choice, if obtained later, requires a versioned amendment and explicit comparison rather than silently rewriting this run.

## Actual experiment

For each seed 42, 123, 2026:

- Global model: initialize the first two blocks from the pinned language-pretrained GPT-2 checkpoint and other layers randomly, then optimize jointly across all registered regional panels and all ten constituents. One shared model is trained per seed, not ten constituent models mislabeled global. Every eligible A1 training target is counted once in each complete epoch.
- S2: evaluate the validation-selected global checkpoint without regional updates.
- S1: for each already-registered S1-feasible region/constituent panel, restore a fresh copy of that seed's global best checkpoint, freeze attention projections, and fit the existing 2010-2014 adaptation subset. All tiles of the same panel are trained together; region B never inherits region A's adapted parameters.
- S3: restore that seed's saved initial pretrained state, before any global water training, and train on all A1 training cells of the regional panel. This is regional-only learning, not a randomly initialized GPT-2 ablation.

All runs use Adam (not AdamW), learning rate 1e-4, up to 16 origins per same-tile batch, and masked MSE. No validation-driven hyperparameter sweep. Best and last/optimizer checkpoints and RNG state are saved at epoch boundaries. Completed arms are not refitted when explicitly resumed; incomplete arms resume from their last complete epoch. The launcher starts a new campaign, so an interrupted campaign must be resumed with its original run path, not by launching a new preparation job.

The three-seed regional S1/S2/S3 comparison uses the predeclared S1-feasible panels. S2 also retains a full validation result across all training-supported panels. These are distinct scopes, never silently pooled. Baseline predictions are reused on the exact matched regional cohort. The baseline seed remains its original 42; repeating its scores alongside the three neural seeds does not create three independent baseline runs.

No role-3 query targets or protected-fold targets are materialized or scored. Reported selection metrics are development validation results, not independent final-test estimates. Pretraining-value ablations, additional neural controls, final held-out evaluation, region uncertainty analysis and source-permission review remain separate unfinished study items.

## Resources and execution

Run `bash scripts/submit_gpt2_water.sh` on the submission host after obtaining the reviewed script. The shell only submits jobs and saves IDs. Python, source and weight downloads, reshaping, model fitting, evaluation and hashing all occur on compute nodes. No Git executable or advisory file lock is used at runtime. No package installation or modification of the existing `.venv-hydrocast-dev-py39` environment is performed. PyTorch >=2.0, NumPy and safetensors must be importable there.

The chain requests preparation: 4 CPUs/128 GiB/4h; global array: three tasks of 40 CPUs/128 GiB/20 days (up to 120 CPUs); regional array: thirty tasks, at most ten concurrently, each 40 CPUs/128 GiB/20 days (up to 400 CPUs); report: 4 CPUs/32 GiB/2h. These are scheduler ceilings, not runtime forecasts. Independent seeds and regional fits are parallelized; a single model is NOT distributed across nodes. Allocated CPUs are not a claim of continuous CPU utilization. No GPU is requested.

The prep job is held until the dependency chain is registered, then released. Submission errors cancel only the jobs from that invocation. Existing active `hc_gpt2_*` campaigns cause a non-destructive stop. Job IDs are saved to `results/gpt2_water_<PREP>_jobs.tsv`; data and checkpoints go to `results/reference_gpt2_water_<PREP>`. Keep sufficient quota for many regional model and optimizer checkpoints. A 20-day timeout is a technical interruption, not convergence or experiment completion.

## Verification scope

Local tests use small synthetic data and reduced-width models for complete global/S1/S3 fitting, checkpoint reload and matched reporting. Separate full-width synthetic forward/backward execution checks the actual 768-dimensional model (14,408,556 parameters). Actual pretrained weights and production HPC data have not been executed in the assistant's local environment. The HPC preparation stage verifies the real downloaded weight SHA-256 and a full-width pretrained forward pass before dependent training starts. Software tests do not establish forecasting efficacy.
