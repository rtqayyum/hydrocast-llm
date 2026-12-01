# Checkpoint-safe CPU64 continuation

This launcher targets only the existing prepared campaign `reference_gpt2_water_3129357` and old scheduler IDs 3129358 (global array), 3129359 (regional array), and 3129360 (report). It is not a generic cancellation utility.

## What changes

- Global: three single-node jobs, 64 allocated CPUs and 128 GiB each (192 CPUs maximum), replacing three 40-CPU jobs.
- Regional: 30 shards, at most six simultaneous single-node jobs, 64 CPUs and 128 GiB each (384 CPUs maximum).
- Fitting time ceilings remain 20 days. The handoff has 2 CPUs/8 GiB and four hours; the final report has 4 CPUs/32 GiB.
- Each global job times disposable model updates using 8, 16, 32, 40 and 64 threads, on the same 16 sampled training batches, in two opposite-order passes. It selects the fastest measured thread count. This sample is for timing only; model and optimizer updates are discarded, and production fitting retains every eligible training cell. Validation values do not select CPU settings. Small timing trials do not guarantee full-epoch speedup. A smaller thread count can win even though 64 CPUs are allocated.
- The original training module's `main()` (which caps threads at 40) is not invoked. The wrapper verifies the original module bytes, imports it, and calls the same Dataset, fit and report functions with explicit thread settings. No original source or policy files are edited.

This is single-process CPU training per seed, not distributed training. Allocating 400 CPUs across nodes does not automatically parallelize one global model. CPU thread-count changes can cause floating-point differences; bitwise continuation is not claimed.

## Checkpoint safety and stopping

All new dependency-linked jobs are accepted before releasing the held handoff. An incomplete submission cancels only newly submitted jobs and leaves the old campaign running.

On a compute node, the handoff verifies the prepared data and pinned sources, then copies `initial.pt`, `last.pt`, `best.pt` and hash sidecars for every seed. It checks identities, completed-epoch counters and agreement between the saved best metric and the last checkpoint. Optimizer state and PyTorch RNG state are retained. It waits up to three hours for consistent completed-epoch checkpoints and does not cancel old jobs if snapshots cannot be obtained.

Only after all three verified snapshots exist does the handoff cancel the three specifically named old jobs, check that they have left the queue, and permit new training. It refuses the automatic handoff if regional/report work is already active when checked. Original result files remain untouched. Training since each copied snapshot is repeated, including unfinished epochs; the old trainer has no mid-epoch checkpoint. If cancellation succeeds but a later verification or queue check fails, snapshots remain available and downstream training stays blocked.

The new run is `results/reference_gpt2_cpu64_<handoff_jobid>`. Prepared tiles and pretrained weights are reused through symlinks; keep the original prepared run. Source files and metadata are byte-for-byte copied, so checkpoint dataset/policy identities remain valid. No preprocessing, split changes, normalization fitting, package installation, or model-weight download is performed.

## Joint model retention and progress

After each global fit finishes, it makes a physically separate read-only copy of initial, best and last checkpoints, with manifests and epoch/configuration files, under `joint_global_archive/seed<seed>/`. Regional jobs depend on all global jobs, including successful archival, and check that global files still match their archive before and after regional work. This archive is on the same filesystem, not an offsite backup.

Logs contain `HC_PROGRESS` with epoch, batch count/percentage, actual masked target cells consumed, training elapsed seconds and an approximate training-phase remainder. That estimate excludes validation and checkpoint writes. Validation start/completion and global-copy preservation have separate markers. Early stopping prevents a reliable total-campaign ETA.

## Validation status

16 local tests passed on synthetic checkpoints and mocked scheduler commands: correct/incorrect identities, corrupt hashes, incompatible best/last state, missing completed epochs, optimizer/RNG preservation, preserved original bytes, scoped job filtering/cancellation, refusal of active descendants, archive independence and read-only permissions, progress accounting, disposable timing updates, full dependency submission, partial-submission rollback, and duplicate launch guards. Bash syntax checks passed for the launcher and generated batch scripts.

These tests are not a production HPC run, a full-width performance benchmark, or a measured speedup. The prepared production tensors and live cluster remain unavailable to the assistant runtime. No HPC job is stopped or submitted by committing these files; the user must execute the launcher.
