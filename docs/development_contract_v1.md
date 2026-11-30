# Development data contract v1

Consumes the completed regional panel index, not original raw measurements. User-reported input: job 3129326, 338 regions, 2,473 pairs, 625,497 station-constituent nodes and 6,861,086 candidate cells.

## Scope and methodology

Implements the water-specific settings of HydroCast_LLM_Methodology_Chapter_v1_0.docx (Sections 4, 5 and 7; Appendix B), not a claim of an identical traffic-data split.

1. Include every seven-day bin covering the earliest/latest indexed exact dates. Do not compress empty time, truncate at 1980, or sample rows. The last bin must already have ended by the recorded scan date. An interval covering 1894-08-30 through 2025-08-06 contains 6,833 bins, bounded 1894-08-28 through 2025-08-11. Mathematical bin edges are not additional observations.
2. Assign first floor(0.8K) bins to training, next floor(0.1K) to validation, and the remainder to DEVELOPMENT queries. For the reported extent this gives training through 1999-05-31, validation 1999-06-01 through 2012-07-02, and queries from 2012-07-03. Eighty percent of calendar bins is NOT eighty percent of records. This outcome is exposed for feasibility review before model fitting, not silently replaced by random row splitting.
3. Adaptation is the last floor(0.1K) bins inside training, beginning 1986-04-29 for that extent. It intentionally overlaps Stage-1 fitting. Purge labels not fully reported by the end of their training/validation fitting period.
4. Load the existing strict fold map by explicit station ID, never by an assumed array order. Conservatively reserve all of fold 4, unknown legacy memberships, and metadata-linked closures before node selection or transform fitting. Connections are whole PFAF-4 region, shared MAIN_BAS, existing strict component, shared LINKNO/merged_LINKNO, and exact coordinates. Missing identifiers are not merged as though they identified a shared feature. Unknown MAIN_BAS is conservatively reserved. Whole-region closure can substantially expand the protected set; report rather than weaken it to inflate training counts.
5. All remaining queries are DEVELOPMENTAL because prior experiments informed this project. This does not claim a complete record-level exposure audit, resolution of every cross-provider duplicate, or new independent final evaluation. A final/transfer assessment requires its own manifest. No protected fold is trained or scored here.
6. Select a station-constituent using only at least 24 fully available observed training bins spanning two calendar years. A training panel requires at least five such stations and 256 supervised training cells across 26 origins. Validation selection requires 20 cells across four origins; it is a feasibility flag, NOT a retrospective node-selection rule. Panel support columns describe station-supported cells before the panel gate; the role-count file describes final assignments. S1 feasibility additionally requires at least one adaptation cell, not a claim of sufficient statistical power.
7. Order eligible nodes deterministically by latitude, longitude and station ID. This is the declared geographic fallback, NOT verified river routing or topological order. Tile at 256 nodes without moving any node between regions or connected exclusion groups. All tiles share their region-constituent model.
8. Fit min/max per selected region-constituent and station/panel fallback medians on fully available observed training bins only. A constant channel uses scale one. Values outside the range will not be clipped. This is fitted preprocessing, not model training. Carry-forward completion is provided as a tested <=2-bin function but no dense histories or wavelet features are materialized here.

## Existing inputs (no new dataset download)

- results/reference_panel_index_3129326 (hash-checked index and dependency catalog)
- referenced corrected daily/weekly reconstruction arrays (weekly and candidate arrays are read; the archive is not reopened)
- original wqms_site_info.csv (checked against recorded ledger provenance)
- results/g1_split_feasibility_3124931/provisional_spatial_folds.npz, keys station_ids, strict_fold, strict_component. Missing/mismatched identities stop, not guessed.

## Outputs

- calendar.json and policy.json: explicit dates, percentages, thresholds and scope
- station_exclusion_groups.csv: metadata closure and reservations
- node_training_support.csv and region_training_support.csv: eligibility and excluded support
- model_nodes.csv and tiles.csv: stable identities, geographic order, order hashes, median values
- transforms.json: per-panel training-only min/max and fallback statistics
- roles/000.npy etc.: role, adaptation subset flag and tile, aligned row-for-row to existing candidate_windows.npy; no labels copied
- candidate_role_counts.csv: exhaustive disjoint accounting over every candidate cell
- input_hashes.json, role_schema.json, summary.json: reproducibility and boundaries

No Git, package install, old lock, shared latest pointer, original observation rescan, source-array overwrite or prediction scoring. All work runs in a compute allocation. The bootstrap downloads only one pinned/checksummed source module. CLI refuses login-node context and refuses existing outputs.

## Remaining work

This is not a final test manifest or a complete source-faithful input tensor: waveform/trend reconciliation, model implementation and permissions remain explicit. Model-ready and training-authorized flags remain false. Zero eligible panels are reported honestly rather than changing thresholds. Keep original ledgers, panel index and prior fold map as immutable dependencies.

MAIN_BAS semantics: HydroATLAS Technical Documentation v1.0.1, Appendix 1, page 11, https://data.hydrosheds.org/file/technical-documentation/HydroATLAS_TechDoc_v10_1.pdf . The field groups drainage units by their downstream main-basin sink, including associated endorheic areas; using it here is a conservative exclusion rule, not a guarantee of statistical independence.
