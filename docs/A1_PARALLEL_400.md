# A1 classical campaign: up to 400 allocated CPUs

This changes orchestration, not the scientific experiment. The two source modules are pinned at `e95cf9646c51030d5fc707d91cca43e17ccf0439` with SHA-256 verification. The existing A1 protected records, calendar, feature selection, hyperparameters, seed 42, and validation-only reporting stay unchanged. It does not implement GPT-2 or neural regional adaptation.

| Stage | Independent jobs | CPUs/job | RAM/job | Requested time ceiling |
| --- | ---: | ---: | ---: | --- |
| Prepare shared data | 1 | 4 | 128 GiB | 4 hours |
| Train constituents | 10 array tasks, max 10 concurrent | 40 | 128 GiB | 20 days/task |
| Consolidate results | 1 | 2 | 16 GiB | 1 hour |

Maximum training request: 400 CPUs and 1,280 GiB (1.25 TiB) summed over ten tasks. Memory is not one shared pool. Each task runs on one node and trains one constituent's ridge and 100-tree random forest sequentially. All eligible training rows for that constituent are passed to its estimator. Forest `n_jobs` equals the task allocation (40); BLAS/OpenMP thread counts remain 1 to avoid nested thread multiplication. Ridge and I/O phases will not occupy all 40 CPUs. This is not a claimed 25x speedup or a distributed single-estimator implementation.

Actual admission, running concurrency, node placement, and 20-day eligibility depend on cluster partition/account/QoS limits. These private limits have not been verified from this environment. No runtime estimate is implied; jobs release resources when they finish.

Run `bash scripts/submit_a1_parallel_400.sh` once from the project checkout containing this version. Only shell/scheduler orchestration and a small job-ID record run on the submission host. Python, code verification, dataset preparation, fitting, and reporting run on compute nodes. No runtime Git, package installation, legacy lock access, shared latest pointer, or raw-observation rescan.

Do not run the previous single-node A1 launcher simultaneously. This launcher checks active names `hc_train_a1`, `hc_a1p_prep`, `hc_a1p_fit`, `hc_a1p_report` and stops without cancelling any pre-existing job. It does not retrospectively reuse an already-completed older campaign. Queue checks are not an atomic multi-invocation lock; use one submission terminal.

Preparation is initially submitted held. Training depends on successful preparation; the report depends on successful completion of all array tasks. Only after all three submissions and the job-ID record succeed is preparation released. If submission fails, cleanup cancels only IDs created by that invocation. There is deliberately no `singleton` dependency on training tasks, because that could serialize the intended array.

Job IDs: `results/a1_parallel_<PREP_ID>_jobs.tsv`.
Run: `results/reference_training_a1_parallel_<PREP_ID>/`.
Contract: `results/reference_contract_a1_parallel_<PREP_ID>/`.
Logs: `logs/hc_a1p_prep_<ID>.out`, `logs/hc_a1p_fit_<ARRAY_ID>_<INDEX>.out`, `logs/hc_a1p_report_<ID>.out` (and `.err`).

Array index order: TEMP, EC, pH, DO, NO3N, NO2N, TP, TRP, TSS, TN.
Completion: `PARALLEL_TRAINING_CAMPAIGN_COMPLETE:` in the report log, plus successful Slurm accounting. Constituent jobs may explicitly skip insufficient support; the final report preserves that distinction.

18 local synthetic/orchestration tests cover the fixed resource request, stage separation, all ten worker mappings, input checks, duplicate-output prevention, and submission rollback. They do not benchmark 400 CPUs or access production HPC data.
