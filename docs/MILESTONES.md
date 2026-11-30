# Reference-weekly branch: finite implementation sequence

This branch implements the methodology in `HydroCast_LLM_Methodology_Chapter_v1_0.docx`. The chapter is a project document, not a claim that the new experiments already ran.

| Milestone | Implementation status | Exit artifact |
|---|---|---|
| Preserve prior work | Baseline archival branch created; legacy README preserved | Original commit and migration notes |
| Full-history metadata inventory | Implemented, synthetic tests available; HPC execution pending | Local date ranges and station/constituent/week presence |
| Verified regionalization | Not complete; direct basin fields inventoried without parent guessing | Level-4 membership, exclusion units, node order |
| Raw-exact weekly corpus | Not yet implemented in this branch | Provenance ledger, eligibility, origin and split manifests |
| Reference GPT model and stage freezing | Not yet implemented | Source reconciliation, shape and gradient tests |
| Global and regional S1/S2/S3 | Not yet implemented | Registered checkpoints, exposures and predictions |
| Classical/neural baselines and fixed ablations | Not yet implemented | Matched target-key comparisons |
| Final evaluation and manuscript | Not complete | Locked evaluation and complete negative/positive findings |

## Fixed direction

Use all eligible records in the training partition, not all held-out labels. The core is ten constituents; inventory all 100. Forecast next week's observed-day mean from twelve past weekly bins. Keep raw/trend streams separate, fit transforms on authorized fitting records only, and freeze attention during the reference-style regional adaptation stage. Existing Qwen studies are prior development evidence, not the completed GPT-based regional study.

The 1980-01-07 bin anchor does not restrict source dates. This census reads earlier observations. An eventual analysis calendar must be explicit; a rare 1894 observation alone cannot establish support for continuous forecasting since 1894.

## Bounded remaining source questions

Confirm archived reference code and supplement settings for the wavelet operator, active-block behavior, normalization scope and stage-specific freezing before claiming exact fidelity. Record discrepancies once. Do not replace the verified procedure with an unbounded hyperparameter search.

## Completion rule

Proceed when technical and data-integrity contracts pass. A weak predictive score is retained as a result, not a trigger for an unregistered new experiment. No outcome-based deletion of constituents or regions. Formal gates and permissions remain independently documented.
