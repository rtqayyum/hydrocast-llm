# Development-contract retention review

## Observed result (user-supplied HPC report)

Job 3129343 completed in 40 seconds, exit 0:0. It reserved 6,739,072 of
6,861,086 candidate cells (98.2217%) and 143,821 of 151,859 registered
stations. Only 49,737 training cells, 11,759 validation cells and 3,995
development-query cells remain after all rules. There are 29 training panels,
671 selected station-constituent nodes, and 19 S1-selection-feasible panels.
This is execution success, NOT approval of full-corpus scientific feasibility.
Do not label a subsequent 49,737-cell run full-dataset global training.

## Two design concerns

The v1 reservation function unions exact-coordinate/reach matches, legacy strict
components, MAIN_BAS and whole regional membership. It marks an entire resulting
component reserved when ANY member is fold 4, has missing legacy fold/component,
or has missing MAIN_BAS. Unknown membership is not the same evidence as actual
protected-fold membership. Actual protected records must remain protected while
these effects are separated; counts alone do not prove which links are invalid.

The v1 calendar takes 80/10/10 of the entire 1894-2025 calendar. Its training end
is 1999-05-31, not a boundary retaining 80% of observations. The prior rule was an
explicit HydroCast design choice, not an established requirement of traffic
forecasting. A proposed amendment would use all eligible pre-2015 training
history, 2015-2019 development validation and 2020-onward developmental queries.
The diagnostic counts that single alternative without applying it, dropping old
history, choosing based on prediction scores, or declaring fresh test data.
Any actual change requires a documented protocol amendment and regenerated
training-only transforms. Previously exposed development outcomes do not become
independent test evidence by renaming or repartitioning them.

## Bounded diagnostic

Run hpc/contract_diagnostics.sbatch through Slurm with project chdir and explicit
log paths. All Python, metadata reading and hashing execute on a compute node.
It downloads one pinned 15.9 KB source, checks SHA-256, and runs without Git,
package installs, shared lock access, or latest-pointer mutation. Outbound HTTPS
is required only for that source retrieval.

Inputs: completed contract 3129343, referenced panel-index files, station linkage
metadata and candidate-window arrays. Daily/weekly concentration arrays and
transforms are never opened; the original observation archive is not rescanned.
Inputs and existing reservations/roles stay unchanged. New results have a
job-specific path reference_contract_diagnostics_<job>.

Outputs:
- seed_counts.csv: overlapping counts for explicit fold4, unknown fold, unknown
  legacy component, and missing main-basin seeds. Do not add overlapping counts.
- reservation_attribution.csv: disjoint categories under the CURRENT full graph:
  a component containing actual fold4, one seeded ONLY by unknown metadata, or
  an unreserved component. These categories reconcile all indexed candidates.
- reservation_link_stages.csv: cumulative unions in the declared order of
  location/reaches, legacy components, main basin, and region. Marginal effects
  depend on this ordering and are not causal estimates or alternative approvals.
  The last stage must exactly reproduce every saved component and reservation.
- reservation_components.csv: sizes, candidate counts and seed types by component.
- calendar_capacity.csv: candidate timing in the existing calendar and the single
  fixed-2014/2019 proposal, stratified by current reservation category. Counts are
  BEFORE node/panel selection and reporting-delay purges, not training counts.
  Boundary-straddling weeks in the proposal have their own excluded category.

Exit condition: reproduce saved reservation totals and explain their metadata
origin. Then decide a single documented split amendment. Do not launch a sweep
of holdout policies to maximize forecast scores or silently release fold 4.
The primary represented-region temporal experiment and a truly unseen-region
transfer experiment answer different questions and must be specified separately.

## Verification

14 new synthetic tests pass locally, including an end-to-end fixture with no
measurement arrays, immutable-input checks, exact closure reproduction,
unknown-only expansion, input corruption rejection, boundary-week accounting,
pre-1980 retention, output no-overwrite, and login-node CLI rejection. The batch
and pasteable wrapper pass bash -n. Remote source blob matches tested bytes.
No actual HPC diagnostic job has been executed from this chat.
