# Full-history exact daily and weekly core construction

This stage follows `history-v1` and `geography-v1`. It produces numeric ledgers,
not fitted models, approved final splits, dense tensors or forecasting scores.
No original file or prior experiment is overwritten. All raw/derived values stay
on HPC; never commit these run outputs to the public repository.

## Scope and fixed policies

- Scan the same original CSV member once; require its SHA-256 and metadata counts
  to match the completed full-history scan. No 1980/1992 cutoff or percentage sample.
- Reconstruct all dates for the ten registered core targets: TEMP, EC, pH, DO,
  NO3N, NO2N, TP, TRP, TSS, TN. The other 90 constituents retain their previous
  inventories, but do NOT receive numerical reconstruction in this core stage.
- Preserve all original core records, including ineligible providers, raw values,
  unit strings, qualifiers, detection limits and ordinal row identities. Invalid
  dates, future dates and unknown stations remain quarantined rather than repaired.
- Reuse the earlier core source subset: WQP, GEMSTAT, WATERBASE, IWRMC, CNEMC,
  Camels-CH-Chem, UK-EA. This eligibility allowlist is not a license approval.
  Expanding providers is a separate policy change, not a hidden consequence of
  saying "full dataset". All other core-provider rows remain in raw ledgers and
  reason counts. A source-restricted day is not rescued by another row on that day.
- Use the local `wq_variable_list.csv` target units and plausible physical limits.
  Only exact unit-label matches and the three previously reviewed UK-EA factor-one
  aliases are admitted. There is no mass-basis inference, ion/nutrient conversion,
  global IQR filter, ROS substitution, detection-limit substitution, or target imputation.
- A daily key is station x constituent x date. All mapped, date-valid raw rows on
  that key must satisfy blank limit qualifier, finite value, physical bounds,
  source policy and unit policy. Any failure rejects the daily representative.
- Collapse identical within-provider signatures (station, day, source, original
  unit label, numerical value, qualifier, detection-limit string). This is an
  operational duplicate definition, not proof of independent samples. It does
  NOT resolve cross-provider duplicates or coincident-but-distinct true samples.
  `distinct_samples` means distinct signatures under this policy. The complete
  raw ledger and representative-row lineage remain available for review.
- Average retained signatures within a day; average retained daily values within
  each right-closed seven-day bin, giving each measured day equal weight. For pH
  this predicts the reported pH scale, not averaged hydrogen-ion concentration.
- A missing day/week stays missing. Weekly values describe days actually measured,
  not unobserved portions of the week. Store every exact daily value to enable
  later as-of loading, not only fully aggregated weekly means.

The source variable registry supplies fixed plausibility bounds; they are not
estimated using held-out values. Original qualifiers may have their own provider
quality process. This stage cannot certify unrecorded upstream data processing.

## Time and candidate origins

Weeks end Monday, anchored at 1980-01-07; negative indexes preserve older history.
Daily availability is sample date + 7 simulated reporting days. No fabricated
collection hour or verified laboratory release timestamp is implied.

At target week j, the origin is the end of week j-1. The twelve historical bins
are j-12..j-1. Under exactly seven reporting days the most recent historical bin
is entirely unavailable; weeks j-12..j-2 are available. Candidate target cells
require at least three actually observed available bins and a newest usable
measurement no older than 28 days. Filled values never count as observations.
The program stores origin/index records; it does NOT fill historical inputs yet.

These are all-history candidate counts, NOT training eligibility. The 24-training-
bin/two-year station rule, >=5 stations per regional panel, training/validation
support thresholds, node selection, tiling, scalers and connected holdouts must
be applied after a calendar and exposure-aware split manifest is fixed. Final
query outcome values must not determine station selection or preprocessing fit.

## Files and computational arrangement

One scan produces 10 x 32 compressed raw-ledger shards. A deterministic
station_index modulo 32 routes all rows for a station/constituent to one task,
so duplicate and mixed-qualifier days are never split across tasks or CSV chunks.
The 320 reduction tasks process the complete shards and create:

- `raw/NNN.csv.gz`: original core fields, record ordinal, normalized numeric
  interpretation, station/date coordinates and overlapping exclusion reason bits.
- `core_metadata_quarantine.csv.gz`: core rows with unusable metadata.
- `reduced/NNN/day_decisions.csv.gz`: accepted/rejected daily keys and row counts.
- `reduced/NNN/accepted_lineage.csv.gz`: every accepted source-row ordinal and its
  representative signature-row ordinal. Source member hash + ordinal is record ID.
- `reduced/NNN/daily_exact.npy`: exact daily values, counts and simulated availability.
- `reduced/NNN/weekly_observed.npy`: observed-week values, daily support and availability.
- `reduced/NNN/candidate_windows.npy`: issuance/history-supported target indexes.
- `reduced/NNN/station_support.csv`: counts/dates only; no normalized labels or scores.
- `core_reconstruction.csv`, `region_weekly_support.csv`, `summary.json`: reconciled
  full-history summaries. Weekly node counts are not independent sample counts.

Daily membership is recovered via station/day in the raw ledger; weekly membership
is the seven-day bin of daily rows. Missing labels are absent rows, not zero values.
No extra full raw archive is extracted. The raw ledger and lineage increase disk
usage; confirm project quota before execution. Filesystem free space is not quota.

## HPC execution and recovery

Use a separate pinned code checkout under PROJECT/.code; keep the existing Python
3.9 environment (NumPy, pandas). No dependency installation is performed.

```
export HC_PROJECT_ROOT="$HOME/hpc/hydrocast-llm"
export HC_PYTHON="$HC_PROJECT_ROOT/.venv-ml-cpu-py39/bin/python"
bash <PINNED_CODE>/scripts/submit_reference_ledger.sh
```

Allocation: scan 4 CPUs/16 GiB; 320 reductions at 2 CPUs/8 GiB each, at most 32
concurrent by default; merge 4 CPUs/8 GiB. Requested wall times are limits, not
predictions. The scan has a sequential ZIP/CSV section; reduction is parallel.

All code/configuration and source-run pointers are snapshotted before submission.
The checksum file protects snapshots. Scan verifies the original CSV bytes against
history; reduce verifies its raw shard; merge verifies every derived output and
reconciles station, region and core counts. Completed outputs are never accepted
based on a success filename alone. Original measurement values are never changed.

On failure, inspect the actual stderr and `failure_*.json`. Once no hc_weekly jobs
remain active, the same snapshots can resume:

```
export HC_LEDGER_RESUME_RUN="$(cat "$HC_PROJECT_ROOT/results/reference_ledger_latest.txt")"
bash <PINNED_CODE>/scripts/submit_reference_ledger.sh
```

A completed scan/reduction is reused only if hashes match. An incomplete scan
restarts at the beginning of the compressed member and overwrites only that run's
incomplete derived raw shards. Changed code/policies need a new run, not a silent
resume. Existing experiments and raw archives are not deleted.

## Provenance and limitations

Policies follow the methodology chapter's raw-exact, observed-day averaging and
seven-day availability definitions. Conservative unit/source checks reuse the
reviewed earlier project raw-exact reconstruction. The duplicate definition is
explicitly source-aware as required by the new chapter, unlike earlier pilot code
that could collapse signatures across sources; this change is recorded here.
The original dataset's cleaning implementation also illustrates why publisher
ROS/IQR-processed outputs must not be substituted for raw exact measurements.

Source implementation reviewed: SustainableWaterSystems/Caravan-Qual,
`code/Caravan-Qual/create_Caravan-Qual_csvs.py`, blob
`53332815b73fb52b8f3f21faf3d98570a9a312e5`.
No new scientific gate, source license approval, operational availability claim,
model accuracy or final-test result follows merely from this stage completing.
