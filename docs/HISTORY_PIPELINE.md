# Full-history census: data contract and HPC operation

## Inputs and source-derived schema

The inspected HPC reconstruction source reads `auxiliary.zip/combined_wqms_dataset.csv` with `wqms_id`, `dates`, `variable`, `source`, `raw_unit`, `limit_flag`, `raw_obs` and detection-limit fields. This milestone projects only the first six metadata fields. It deliberately does not load `raw_obs` or detection-limit values. Constituent aliases come from the archive's `wq_variable_list.csv`; the full constituent inventory comes from `Caravan-Qual_zarr_variables.csv`. Station identities and explicitly named basin metadata come from `wqms_site_info.csv`.

The old reconstruction constrained dates to the 1980-based Zarr grid. The new census has no such restriction. Dates are parsed strictly as day-first `D/M/YYYY` or ISO `YYYY-MM-DD`; impossible dates and unrecognized formats are quarantined, never coerced into a different date. Date-only precision is preserved. Bin coordinates use the methodology's right-closed weeks ending on Monday, anchored at 1980-01-07. The anchor is **not a start cutoff**; earlier dates have negative bin indices.

## Safe code checkout

Keep the existing project directory and all its local files. Put the new code in a separate child checkout:

```bash
ROOT="$HOME/hpc/hydrocast-llm"
mkdir -p "$ROOT/.code"
git clone --single-branch --branch reference-weekly-v1 \
  https://github.com/rtqayyum/hydrocast-llm.git "$ROOT/.code/reference-weekly-v1"
export HC_PROJECT_ROOT="$ROOT"
bash "$ROOT/.code/reference-weekly-v1/scripts/submit_reference_history.sh"
```

If the checkout already exists, do not overwrite or force-reset it. Check its revision and working tree. Each submission snapshots its code, configuration and shell script, so later branch updates cannot change a queued job's implementation.

## Resources

- Scan: 4 CPUs, 8 GiB, 4-hour scheduling limit. The compressed CSV has a sequential decompression/parsing section; more CPUs do not remove that bottleneck.
- Coverage: one task per registered constituent (100 expected), 1 CPU and 8 GiB each, maximum 32 simultaneous tasks by default. Each task verifies its metadata shard and writes its own results.
- Merge: 2 CPUs, 8 GiB, 30-minute limit; starts after all coverage tasks succeed.

Limits are not runtime estimates. The binary metadata index uses eight bytes per mapped, parseable, nonfuture raw row before derived coverage outputs. No duplicate full raw archive is extracted. Record actual quota and source sizes before larger later-stage processing.

## Outputs

`results/reference_history_latest.txt` points to the run. `scan.json` records raw row accounting and a streaming SHA-256 of the actual CSV member. `raw_year_counts.csv` covers all parseable dates, including dates whose identities are quarantined. `constituent_history.csv` covers mapped nonfuture records. These denominators differ intentionally and reconcile through the quarantine union count.

`coverage/NNN/station_support.csv` and `station_week_presence.npy` contain observation-presence statistics for every registered constituent. Presence counts include censored and other raw qualifiers and collapse duplicate dates **only for coverage**, not for numeric daily aggregation. `source_unit_flags.csv` preserves the source/unit/qualifier count matrix for later policy checks.

`basin_level12_presence.csv` and `basin_level4_presence.csv` use only direct metadata fields, with empty outputs when absent. They are not approved region registries. A verified hierarchy lookup or spatial join remains necessary for the regional model.

A run can complete with quarantined metadata rows. `summary.json` explicitly records this. No scientific gate, license review, raw-exact reconstruction or model readiness is inferred from the success marker `FULL_HISTORY_METADATA_COMPLETE`.

## Monitor, report and resume

```bash
export HC_PROJECT_ROOT="$HOME/hpc/hydrocast-llm"
watch -n 30 bash "$HC_PROJECT_ROOT/.code/reference-weekly-v1/scripts/report_reference_history.sh"
```

After completion, share `HISTORY_REPORT.md` and `summary.json`. Do not send the binary observation index to GitHub. On failure, inspect the per-job stderr and `failure_*.json` before resubmitting. Once no history jobs remain active, an explicitly named run can be resumed:

```bash
export HC_RESUME_RUN="$(cat "$HC_PROJECT_ROOT/results/reference_history_latest.txt")"
bash "$HC_PROJECT_ROOT/.code/reference-weekly-v1/scripts/submit_reference_history.sh"
```

Completed scan/coverage outputs are reused under matching code/input fingerprints. An interrupted scan is restarted from the beginning because a compressed CSV is not safely seek-resumable at an arbitrary row; this overwrites only this run's derived metadata shards. Other projects and raw data are never modified.

## Next deliverable

Use the actual dates and station support to verify the level-4 region mapping and freeze a metadata-selected calendar. Only then reconstruct value/qualifier/availability-aware daily and weekly ledgers and assign the methodology's train/adaptation/validation/query roles. Do not select regions from model error, silently change weekly to monthly forecasting, or infer a valid weekly target from observation presence alone.
