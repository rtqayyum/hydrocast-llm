# Independent one-GPU HydroCast continuation

This is an execution branch of the current A1 development experiment, not a new independent seed or a full traffic-paper reproduction. It does not cancel, pause, modify, or delete CPU jobs. The shell launcher rolls back only jobs it just submitted if submission of the new chain fails.

## Workspace and copy scope

`~/hpc/hydrocast-llm-gpu/runs/gpu_<PREPARATION_JOB>/` holds physical copies of all neural tiles, pinned model and training source, pretrained weights, policy and split metadata, baseline models and matched predictions, contract artifacts, and coherent completed-epoch CPU checkpoints. No data/checkpoint symlinks or hardlinks are created. The copies contain the complete 2,494,605-training/375,133-validation target partition already prepared. This is NOT a second copy of the entire raw archive or a backup of the entire HPC account.

The only dataset-manifest changes are absolute paths to the copied baseline and contract. Their original hashes and the original manifest remain in lineage/. Imported checkpoint identities are explicitly updated to the relocated manifest hash. Source checkpoints remain unchanged under cpu_imports/ and on the CPU project. The latest valid completed epoch per seed is selected among the two explicitly known CPU runs: reference_gpt2_water_3129357 and reference_gpt2_cpu396_3129735. This happens when preparation runs, not each time a GPU task starts.

The private `environment/` contains PyTorch 2.5.1 CUDA 11.8, NumPy 1.26.4 and safetensors 0.7.0. It does not change existing CPU environments. Installation happens in longq on a compute node. GPU tasks require actual CUDA and one Slurm-visible GPU; they never fall back to CPU.

## Scheduling

Preparation: longq, four CPUs, 32 GiB, four-hour ceiling. Global: gpuq, array 0-2%1, one GPU per task, 64 requested CPUs, 128 GiB host RAM. Regional: gpuq, array 0-29%1 with afterok dependency on the global array. Report: longq, four CPUs and 32 GiB. The entire new campaign can use at most ONE GPU at any time. All three global seeds and all regional shards execute sequentially within their stage. GPU wall-time uses the advertised gpuq partition maximum, capped at twenty days; site/QoS limits still apply. HC_GPU_CPUS and HC_GPU_TIME allow explicit overrides. The CPU count is an allocation ceiling, not a utilization claim; this driver currently uses at most four PyTorch CPU threads alongside CUDA.

`bash submit_gpu1.sh --resume /absolute/path/to/existing/GPU/run` resubmits against existing GPU checkpoints without repeating preparation. Do not run two launchers concurrently. Active GPU campaign names are checked before submission. No file locks are introduced.

## Numerical and checkpoint policy

The source model, all eligible targets, batch scheduling, normalization, masks, Adam learning rate, 1,000-epoch ceiling, and patience 100 are unchanged. FP32 is used without AMP or TF32. Each original batch of at most 16 origins is processed in microbatches of at most four origins; loss is summed over observed cells and divided by the full batch's observed count before one Adam update. Partial batches are retained. CUDA kernels, dropout streams, and accumulation order may change the numerical trajectory. This is not a bitwise CPU reproduction, and GPU outputs are not extra independent experimental seeds.

Checkpoint replay compares one training-history input on CPU versus GPU with the same weights, dropout disabled, rtol=1e-3 and atol=1e-4. This is a bounded hardware-transfer check, not a population accuracy check. No held-out test outcomes are scored.

The global initial/best/last states are independent of regional states. Final global checkpoints are copied to global_before_regional/seed*/ as read-only files with hashes before any regional task starts. Global S2 uses the selected global checkpoint. S1 restores it for each panel and freezes attention projections; S3 restores the copied initial pretrained state.

`resume.pt` is written every 1,000 optimizer updates, at epoch boundaries, and after a termination-warning signal at the next completed batch. It retains the exact next batch index, accumulated observed count/loss, optimizer state, epoch, best score, patience, and CPU/CUDA RNG states. Latest epoch checkpoints remain in last.pt. Two alternating selection slots prevent an unfinished new best save from corrupting the selection referenced by an older resume state. A paused job exits 75; it does not automatically launch replacement jobs.

## Progress and limitations

Copy progress reports tiles copied/total. GPU progress reports seed, mode, panel, epoch, batches done/total, observed targets done/total, loss and elapsed segment time. Approximate remaining time is for the current training pass only; it excludes validation/checkpoint IO. Total remaining campaign time is unknown because of early stopping and regional runtimes. Validation has separate counters.

Synthetic tests cover real toy-model optimization, uneven-mask accumulation, restored optimizer state, coherent checkpoint copy, frozen regional weights, archives, resumed partial epochs, copy independence after deleting a temporary source fixture, and mocked Slurm single-GPU submission. Tests using CPU execution do not establish CUDA compatibility or throughput. A CUDA-specific test is skipped when no GPU is present. Actual hardware checks run on the allocated GPU. No production speedup has been measured from the authoring environment.

Do not delete original raw data or research lineage simply because a GPU starts. No cleanup of the CPU project is included.
