# Numeric-cache recovery (2026-11-30)

## Observed failure
The uploaded HPC report for `reference_ledger_tr5cCD` records a successful source scan, 171 completed reducer partitions, 149 failures at `Cached numeric value mismatch`, and a cancelled dependent merge. The source scan produced 63,012,055 partitioned core rows. No source rescan is needed.

## Reproduced defect
The scanner computes `v` with `pandas.to_numeric` from the original `raw_obs` strings, then writes a cached float using `%.17g`. The reducer incorrectly applies `pandas.to_numeric` to that cache string again. With pandas 2.2.3, original `0.0007` becomes cache text `0.00069999999999999999`, which can reparse as `0.0006999999999999`. The existing rtol=1e-14, atol=0 check fails. Simply loosening the tolerance would leave this second parsing step in the scientific aggregation.

## Correction
Use Python `float` to decode the binary64 cache serialization, preserving empty NaN and infinity handling. Require exact numeric equality with the original-source recomputation (matching NaNs allowed), not a looser tolerance. Assign the recomputed float array before `reduce_frame` so aggregation does not reparse the string again. Actual mismatches still stop and include capped ordinal/raw/cache diagnostics. Physical bounds, source selection, qualifiers, duplicate rules, dates, reporting lag, and weekly rules are unchanged.

`scripts/ledger_numeric_recovery.py` accepts only the SHA-identified historical ledger blob and materializes this narrow correction plus numeric-policy provenance in a new immutable code snapshot. The historical source remains available for reproducing the original failure. The normal submission script also materializes corrected snapshots; it rejects direct resume of an unfixed legacy snapshot.

## Recovery
Use `scripts/submit_ledger_numeric_recovery.sh` with `HC_LEDGER_RECOVERY_PARENT` set to the failed run. The helper:

1. Verifies the old snapshot, metadata, and completed source-scan identities.
2. Creates a new `results/reference_ledger_recovery_*` directory.
3. Copies only small metadata and the quarantine; reuses parent raw shards by their absolute paths and recorded hashes.
4. Rebuilds **all** derived partitions, including previously completed ones, to avoid mixing old cache-rounded values with corrected values.
5. Runs one previously completed partition and one unfinished partition per affected constituent as pilots; remaining tasks depend on pilot success, and the merge depends on the remaining array.

The old run and its raw/derived files remain unchanged. Keep the parent raw directory: the recovery manifest references it. No model training, raw re-download, original-archive rescan, or scientific-policy change is performed. Checksums verify every parent shard when reduced.

## Validation
Nine local numerical regression tests include the reproduced small-decimal failure, random finite float round trips, underflow-scale values, NaN/infinity, exact mismatch rejection, and eliminating small drift that previously passed tolerance. Repository integration tests additionally recreate the failure in the actual old reducer, execute recovery from existing scan shards, verify parent hashes remain unchanged, test a fresh corrected pipeline, reject mutated shards/metadata, and exercise a mocked Slurm dependency chain. Real HPC recovery remains to be run by the user.

## Run/report
```
export HC_PROJECT_ROOT="$HOME/hpc/hydrocast-llm"
export HC_PYTHON="$HC_PROJECT_ROOT/.venv-ml-cpu-py39/bin/python"
export HC_LEDGER_RECOVERY_PARENT="$HC_PROJECT_ROOT/results/reference_ledger_tr5cCD"
bash scripts/submit_ledger_numeric_recovery.sh
bash scripts/report_ledger_numeric_recovery.sh
```

Completion remains `RAW_EXACT_WEEKLY_CORE_COMPLETE`. The final summary must additionally contain `numeric_cache_policy: python-float-cache-roundtrip-v1`. Weekly forecast eligibility and final model panels remain later milestones, not implied by successful recovery.
