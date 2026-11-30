# Regional hierarchy milestone (metadata only)

## Scope
Reuse a completed `history-v1` census; do not rescan observation rows or read measurement
values. Inspect local raw ZIP directories, locate standard BasinATLAS/HydroBASINS
level-12 DBF attribute tables, and join station `hydrobasin_level12` to reference
`HYBAS_ID`. All previous raw-date quarantines remain unchanged.

### ID distinction
`HYBAS_ID` is an object identifier. Its first four digits are NOT a level-4 region.
`PFAF_ID` is explicitly hierarchical. After an exact reference lookup, its first four
digits name the documented level-4 Pfafstetter unit. Output keys are `pfaf4:1234`,
not invented level-4 `HYBAS_ID` values. Twelve-digit Pfaf codes, ten-digit standard
level-12 basin identifiers, continent agreement and unique mappings are checked.

Source definitions:
- HydroBASINS Technical Documentation v1.c, section 2.2 (page 3) and attribute
  table (pages 6-8):
  https://data.hydrosheds.org/file/technical-documentation/HydroBASINS_TechDoc_v1c.pdf
- HydroATLAS Technical Documentation v1.0.1, Appendix 1 (pages 11-12):
  https://data.hydrosheds.org/file/technical-documentation/HydroATLAS_TechDoc_v10_1.pdf

This is an attribute-hierarchy grouping, not an independent polygon containment
check or a verified station-location survey. A level-4 unit may include coastal or
endorheic groups. It is NOT automatically an independent transfer holdout. Parent
drainage metadata are retained for subsequent connected-holdout construction.

## Supported inputs and failure behavior
Standard dBASE III `.dbf` files with names matching `BasinATLAS*lev12*.dbf` or
`hybas_*lev12*.dbf`, either extracted under the existing raw directory or directly
inside its ZIP files. The customized lake variant is not mixed in. No source file
is extracted or modified. Nested archives and file geodatabases are listed when
recognized but not guessed, downloaded, or silently substituted.

If no supported reference exists, `failure.json` and `reference_inventory.json`
explain what is present. Obtain an explicitly verified reference table in a later
step instead of fabricating a hierarchy. Conflicting mappings fail. Missing local
basin metadata stay in the unmapped-station table. A valid nonmissing basin ID not
found in the reference yields a partial summary and nonzero exit status.

## Run
From a checkout containing this commit:

```bash
export HC_PROJECT_ROOT="$HOME/hpc/hydrocast-llm"
export HC_PYTHON="$HC_PROJECT_ROOT/.venv-ml-cpu-py39/bin/python"
bash scripts/submit_reference_regions.sh
bash scripts/report_reference_regions.sh
```

One CPU, 8 GiB, two-hour scheduling limit. This is an I/O-focused metadata job,
not a new large parallel training run. It creates a new result folder and freezes
its executable code. The submitter never overwrites prior experiments.

## Outputs
- `station_regions.csv`: every station, reference hierarchy and mapping status.
- `unmapped_stations.csv` / `unmatched_basin_ids.json`: explicit omissions.
- `region_constituent_presence.csv`: all registered constituents; counts still
  include raw qualifiers. `UNMAPPED` totals are retained for reconciliation.
- `reconciliation.csv`: sums checked against each completed constituent census.
- `reference_inventory.json` / `reference_provenance.json`: exact local members,
  full DBF SHA256 and source fields.
- `summary.json`: precise scope flags; no numeric targets, no training, no final
  test scoring, no formal gate approval, no connected-holdout claim.

The next stage is raw-exact reconstruction and weekly eligibility. Presence alone
cannot establish 12-week input eligibility or useful forecasts. All years remain
represented; early dates and late records still require source/QC scrutiny.
