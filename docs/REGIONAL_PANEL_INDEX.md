# Regional-panel indexing after the completed numeric recovery

## Observed input milestone

The user-provided report for HPC job 3129323 reports COMPLETED, 0:0,
00:05:06 on 8 allocated CPUs. The corrected run has 320 completed partitions,
25,868,755 exact daily values, 23,693,034 observed station/constituent weeks,
6,861,086 history-supported candidate target cells and 2,473 region-constituent
pairs with exact values. These are NOT counts of final training examples or
independent basins. Core scope remains ten constituents and the recorded
seven-source policy. The summary's permission and formal-gate flags are false.

## This step

Build indexes over the completed arrays, retaining all dates and values. No raw
archive is opened and no daily or weekly values are recomputed. The index uses
source-array paths, byte-content hashes and per-station row offsets; existing
arrays remain required dependencies. No full sliding-window cube is duplicated.

Outputs: `node_index.csv`, `panel_catalog.csv`, `region_year_support.csv`,
`constituent_year_support.csv`, `source_arrays.json`, `input_hashes.json` and
`summary.json`. Station ordering in the index is ONLY an identifier order, not
claimed to be the final model's hydrological/geographical node order. No station
is selected or excluded based on complete-record coverage in this step.

The as-of reader constructs each station's previous 12 right-closed weekly bins
from daily rows whose measurement AND availability dates are no later than the
forecast origin. Missing inputs remain NaN, with observed and origin-eligibility
masks. No median fallback, fitted scaler, smoothing, target loading for prediction,
or model training is performed. Daily records, rather than a retrospectively
complete weekly aggregate, control partial-bin availability. The registered
seven-day delay, minimum three actual historical bins and maximum 28-day age
are retained. The CLI spot-checks first/last candidates per nonempty shard against
the prior saved window metadata; this is not an exhaustive proof for every window.

Global, constituent and region totals must reconcile. Each source array is hashed
before use, and metadata hashes/stat signatures are checked again at the end.
Future and recently measured but not yet released observations must not affect an
origin's input. The existing numerical policy and source filters are unchanged.

## Not yet completed

This is an indexing/reader milestone, NOT a finalized AI training corpus. The
methodology's common calendar, 80/10/10 role allocation, prior-exposure exclusion,
protected fold-4 handling, connected holdouts, training-supported station
selection, final node order, <=256-node tiling, training-only transforms and
reference trend operator remain explicit downstream work. Do not silently select
a final test set by calendar percentages of a sparse nineteenth-century record,
or claim that all 2,473 pairs meet training/validation support criteria.

Annual weekly and candidate counts are attributed to the END date of their weekly
bin; exact-day counts use measurement year. Zero-support intervening years are
implicit zero rows, not removed time steps. No random splits or percentile-based
calendar decisions are made by this code.

## HPC execution

Use `hpc/reference_panel_index.sbatch` via sbatch, specifying project chdir and log
paths. All source fetches, hashing, indexing and Python execution are on a compute
node. The script uses the already installed NumPy environment, not Git or pip. It
fetches one pinned, SHA-256-checked Python source file from the public repository;
outbound HTTPS is required for that source fetch. Download failures stop before
data processing. The completed numerical source archive is not downloaded again.

Each job creates separate job-ID-named code and output directories. No shared
lock or latest pointer is used. Slurm singleton serializes same-name jobs but is
not a substitute for submitting only once; sequential duplicate submissions can
still create redundant indexes. The input and prior result directories must not
be deleted. No site-support intervention is needed for this new isolated job.

Local validation covers synthetic data only. Actual HPC output is pending.
