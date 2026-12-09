# HydroCast-LLM A1 neural baseline comparison: registered first wave

**Primary objective:** independently authored, manuscript-ready water-quality prediction study. These baselines are **additional original experiments**. They do not reproduce the traffic paper's source code or justify claiming that its traffic-specialized baselines were run.

## Experimental identities and comparator scope
- Fixed A1 training observations available by December 31, 2014; fixed A1 validation observations in 2015-2019; reserved/test records are never read or scored.
- Reuse the exact validated station-history features already employed by the 2,494,605-row classical campaign: 12 available past weekly normalized values, 12 observed masks, observed-history fraction and newest-observation age.
- All training rows are used **in each complete epoch**. Exact validation station, panel, target-week and physical target records are fingerprinted and saved. Evaluation is one observed-week target; all methods produce physical-scale predictions for MAE, RMSE and MSE skill.
- **Important architectural comparison caveat:** these six models are pooled station-history encoders and do not use the GPT-2 model's cross-station tile context. The paper must explain the context difference rather than claim architectural parity.
- Constituents: TEMP, EC, pH, DO, NO3N, NO2N, TP, TRP, TSS, TN.
- Architectures: 1-layer LSTM(64), GRU(64), two-layer temporal CNN (48/64), two-layer TransformerEncoder (width64, 4 heads), 26-input MLP(128,64), and **DLinearStyle** (declared custom trend/residual + missingness projection, *not exact DLinear replication*).
- Seeds 42, 123 and 2026; 10 x 6 x 3 = **180 fits**.
- No pretrained weights; AdamW lr=5e-4, weight decay=1e-4; batch size 1024; maximum 100 epochs; early-stopping patience 15 at strictly decreasing observed-cell-weighted normalized validation MSE, min delta 0.0. Config fixed before looking at neural validation metrics.
- Best / last / initial checkpoints, optimizer state for last and hashes preserved. Checkpoint replay and full-row count checked. No test results.
- Resources: independent Slurm longq array, one eight-CPU task per fit; default max concurrent tasks 50 (max **400 allocated CPUs**). Slurm admission limits, memory, other user jobs, and scheduling may reduce actual concurrency. All jobs on compute nodes, no changes or cancellations to GPU jobs.
- The classical-only LaTeX and HTML Table 1 jobs start independently of neural fitting; combined tables require successful completion of all 180 fits.
- Manuscript tables report each constituent in its own units and metric columns. WMAPE is omitted for temperature and pH by the existing protocol. The main paper table displays MAE, RMSE and WMAPE (N/A for those two constituents); a separate supplementary table displays MAE, RMSE and MSE skill against persistence.

## Scientific and computational limitations
1. Full-row training and matching labels do not automatically prove that every comparator is equally competitive or equally tuned. Report fixed hyperparameters and compute budgets.
2. The TransformerEncoder here is **not Informer**, DLinearStyle is **not exact DLinear**, and no traffic-specific STDN/ST-ResNet/Time-LLM/GPT4TS implementation is claimed.
3. Future separate registered studies may faithfully port named methods from the traffic reference when scientifically appropriate to station-week hydrology, with citations and explicit shape/context adaptations.
4. Do not cherry-pick a seed or metric. Report three-seed mean and variation; show negative results.
5. Protected/test scores, S1/S2/S3 regional findings, and statistical uncertainty must be established separately before manuscript claims.

Source: `paper_neural_baselines/neural_baselines.py` and `paper_neural_baselines/paper_tables.py`; launcher `scripts/submit_neural_baselines_400.sh`.
