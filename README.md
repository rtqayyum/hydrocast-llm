# HydroCast-LLM — reference-aligned global-to-regional forecasting

**Active branch: `reference-weekly-v1`. First implemented milestone: full-history metadata census.**

The proposed study learns a shared water-quality forecasting model, then adapts it to basin-region/constituent datasets. The methodology uses 12 weekly input bins and one future observed-week target, a reference-inspired two-block GPT-2 model, and S1/S2/S3 comparisons. These model stages are **not implemented or completed by this commit**.

## Run the first milestone on the existing HPC data

No dataset download, model fit, new prediction, or held-out concentration analysis is performed here. The scanner reads the original `combined_wqms_dataset.csv` inside `auxiliary.zip`, not the Zarr calendar-limited array. It inventories all registered constituents, all parseable historical dates, raw qualifiers, units and providers. There is no 1980/1992 cutoff or 5%/20% sample.

```bash
export HC_PROJECT_ROOT="$HOME/hpc/hydrocast-llm"
bash scripts/submit_reference_history.sh
bash scripts/report_reference_history.sh
```

Use an isolated code checkout and retain the same `HC_PROJECT_ROOT`; see [HPC instructions](docs/HISTORY_PIPELINE.md). The default environment is the existing `.venv-ml-cpu-py39`, with NumPy and pandas. No installation or environment mutation is automatic.

The job chain is a single streaming scan, a per-constituent coverage array, and reconciliation. Coverage defaults to 32 simultaneous one-CPU jobs; override with `HC_HISTORY_CONCURRENCY`. All jobs use `longq` and `limit`. An immutable code snapshot is saved under each run directory.

## What the result establishes

- Exact first/last parseable raw dates and annual counts from **your local release**.
- Per-constituent and per-station date ranges, distinct raw days and occupied weeks.
- Explicit invalid-date, future-date, unmapped-variable and unmapped-station accounting.
- All qualifiers remain included in metadata counts. No concentration values are loaded or interpreted.
- Direct basin fields are summarized only when present. Level-4 parent IDs are **never inferred by truncating digits**.

Weekly presence is **not** raw-exact eligibility or a usable training sample. The corpus still needs value reconciliation, a verified region map, and frozen split/availability manifests. Future dates are reported but quarantined as of the inventory run date.

## Existing work is preserved

The former Phase-0 README is retained at [legacy/README_phase0.md](legacy/README_phase0.md), and the prior repository commit is preserved on `archive/pre-reference-20261130`. Legacy source modules and HPC helpers remain in place until their dependencies are audited. There are no destructive cleanup commands. Raw data, local scripts, environments, checkpoints and prior results must not be deleted or committed.

## Tests and scope

```bash
python -m unittest discover -s tests -p 'test_history*.py' -v
```

Synthetic software tests verify dates, negative weekly indices, accounting, source mutation, metadata corruption and the Slurm dependency chain. They are not scientific results. CI additionally runs the existing project tests.

The full experiment sequence and incomplete milestones are recorded in [docs/MILESTONES.md](docs/MILESTONES.md). The architectural/training method is attributed to Zhang et al., DOI `10.1038/s41467-026-73610-2`; the source data are Caravan-Qual, DOI `10.24416/UU01-39ZXC4`. Source licensing and supplementary-method discrepancies remain explicit and are not automatically cleared by a successful metadata job.
