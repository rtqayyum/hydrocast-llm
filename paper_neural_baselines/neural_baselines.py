"""HydroCast A1 full-data station-history neural baselines (development only).

Six independently registered station-history comparators. This is NOT the
traffic paper's Informer/Time-LLM implementation or a hydrological graph model.
Each task is (constituent, architecture, seed); no random row subsampling.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CORE = ("TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN")
MODELS = ("LSTM", "GRU", "TemporalCNN", "TransformerEncoder", "MLP", "DLinearStyle")
SEEDS = (42, 123, 2026)
VERSION = "hydrocast-a1-neural-cpu-full-v1"
CFG = dict(batch_size=1024, maximum_epochs=100, patience=15, learning_rate=0.0005,
           weight_decay=0.0001, hidden_size=64, dropout=0.1, min_delta=0.0,
           optimizer="AdamW", loss="normalized_cell_weighted_MSE",
           shuffle="whole_training_rows_each_epoch", training_subsample=False)
SCHEMA = np.dtype([("station", "<i4"), ("panel", "<i4"), ("target_week", "<i4"),
    ("origin_day", "<i4"), ("role", "u1"), ("y", "<f8"), ("minimum", "<f8"),
    ("scale", "<f8"), ("persistence", "<f8"), ("station_median", "<f8")])

def require(ok, message):
    if not ok: raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def load(path): return json.loads(Path(path).read_text())

def json_atomic(path, value):
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)

def checkpoint(path, state):
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp); os.replace(tmp, path)
    json_atomic(path.with_suffix(".sha256.json"), {"sha256": sha(path)})

def checkpoint_load(path):
    path = Path(path)
    require(path.is_file() and sha(path) == load(path.with_suffix(".sha256.json"))["sha256"],
            "Checkpoint checksum mismatch")
    return torch.load(path, map_location="cpu", weights_only=True)

class LSTMModel(nn.Module):
    def __init__(self, cell="lstm"):
        super().__init__()
        t = nn.LSTM if cell == "lstm" else nn.GRU
        self.temporal = t(2, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(66, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, x):
        seq = x[:, :12].unsqueeze(-1)
        obs = x[:, 12:24].unsqueeze(-1)
        h, _ = self.temporal(torch.cat([seq, obs], -1))
        return self.head(torch.cat([h[:, -1], x[:, 24:26]], -1)).squeeze(-1)

class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(2, 48, 3, padding=1)
        self.c2 = nn.Conv1d(48, 64, 3, padding=2, dilation=2)
        self.head = nn.Sequential(nn.Linear(66, 48), nn.GELU(), nn.Linear(48, 1))
    def forward(self, x):
        seq = torch.stack((x[:, :12], x[:, 12:24]), 1)
        z = F.gelu(self.c1(seq)); z = F.gelu(self.c2(z))
        return self.head(torch.cat((z.mean(-1), x[:, 24:26]), -1)).squeeze(-1)

class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(2, 64)
        self.position = nn.Parameter(torch.zeros(1, 12, 64))
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128,
                        dropout=0.1, batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(66, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, x):
        seq = torch.stack((x[:, :12], x[:, 12:24]), -1)
        out = self.encoder(self.embedding(seq) + self.position)
        return self.head(torch.cat((out[:, -1], x[:, 24:26]), -1)).squeeze(-1)

class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(26, 128), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class DLinearStyleModel(nn.Module):
    """Decomposition-linear-style baseline with observation metadata, not exact DLinear."""
    def __init__(self):
        super().__init__()
        self.trend = nn.Linear(12, 1)
        self.residual = nn.Linear(12, 1)
        self.missing = nn.Linear(14, 1)
    def forward(self, x):
        seq = x[:, :12]
        # Replicated-edge centered 3-bin running mean, all within past 12 bins.
        padded = F.pad(seq.unsqueeze(1), (1, 1), mode="replicate")
        trend = F.avg_pool1d(padded, 3, stride=1).squeeze(1)
        return (self.trend(trend) + self.residual(seq-trend)
                + self.missing(x[:, 12:26])).squeeze(-1)

def model_make(name):
    makers = {"LSTM":lambda: LSTMModel("lstm"), "GRU":lambda: LSTMModel("gru"),
              "TemporalCNN": CNNModel, "TransformerEncoder": TransformerModel,
              "MLP": MLPModel, "DLinearStyle": DLinearStyleModel}
    require(name in makers, "Unregistered model")
    return makers[name]()

def dataset_load(features, code):
    features = Path(features)
    summary = load(features / "summary.json")
    require(summary["status"] == "baseline_features_complete" and
            summary.get("query_targets_materialized") is False,
            "Wrong frozen development split")
    path = features / code / "summary.json"
    require(sha(path) == summary["output_hashes"][code + "/summary.json"],
            "Changed constituent manifest")
    spec = load(path)
    require(spec["status"] == "prepared", "Constituent not available")
    arrays = {}
    for name, digest in spec["output_hashes"].items():
        p = features / code / name
        require(p.is_file() and not p.is_symlink() and sha(p) == digest, "Changed data: " + str(p))
        arrays[name] = np.load(p, mmap_mode="r", allow_pickle=False)
    xtr, xva = arrays["train_x.npy"], arrays["validation_x.npy"]
    tr, va = arrays["train_records.npy"], arrays["validation_records.npy"]
    require(tr.dtype == va.dtype == SCHEMA, "Records schema differs")
    require(xtr.shape == (len(tr), 26) and xva.shape == (len(va), 26), "Features schema differs")
    require(len(tr) == spec["training_rows"] and len(va) == spec["validation_rows"], "Full-data count differs")
    require(np.all(tr["role"] == 1) and np.all(va["role"] == 2), "Split roles differ")
    require(np.isfinite(xtr).all() and np.isfinite(xva).all(), "Nonfinite features")
    require(np.all(tr["scale"] > 0) and np.all(va["scale"] > 0), "Invalid scale")
    require(np.isfinite(tr["y"]).all() and np.isfinite(va["y"]).all(), "Nonfinite targets")
    # Same A1 calendar as the prior classical jobs. Protected fold remains untouched.
    import datetime
    base = datetime.date(1970, 1, 1)
    cutoff = (datetime.date(2014, 12, 31)-base).days
    valid_end = (datetime.date(2019, 12, 31)-base).days
    tr_end = 3658 + 7 * tr["target_week"].astype(np.int64)
    va_end = 3658 + 7 * va["target_week"].astype(np.int64)
    require(np.all(tr_end <= cutoff), "Unauthorized training target")
    require(np.all((va_end - 6 > cutoff) & (va_end <= valid_end)), "Validation cutoff changed")
    return arrays, spec, sha(features / "summary.json")

def sample_key_digest(records):
    # Canonical contiguous little-endian keyed record fingerprint (includes measured value).
    a = np.empty(len(records), dtype=np.dtype([("station", "<i4"),
        ("panel", "<i4"), ("target_week", "<i4"), ("y", "<f8")]))
    for n in a.dtype.names: a[n] = records[n]
    return hashlib.sha256(a.tobytes()).hexdigest()

def eval_model(model, xva, yva, batch_size=4096, keep_predictions=False):
    model.eval(); sse = 0.; count = 0; outs = []
    with torch.no_grad():
        for i in range(0, len(xva), batch_size):
            x = torch.from_numpy(np.array(xva[i:i+batch_size], dtype=np.float32, copy=True))
            pred = model(x).detach().numpy().astype(np.float64)
            expected = yva[i:i+len(pred)]
            sse += float(np.square(pred-expected).sum(dtype=np.float64)); count += len(pred)
            if keep_predictions: outs.append(pred)
    require(count == len(xva), "Validation incomplete")
    return sse / count, np.concatenate(outs) if keep_predictions else None

def metric_rows(code, seed, name, physical, truth, reference, records):
    rows = []
    for panel in [None] + sorted(map(int, np.unique(records["panel"]))):
        take = np.ones(len(truth), dtype=bool) if panel is None else records["panel"] == panel
        y, p, r = truth[take], physical[take], reference[take]
        error = p-y; mse = float(np.mean(np.square(error, dtype=np.float64)))
        ref = float(np.mean(np.square(r-y, dtype=np.float64)))
        denom = float(np.sum(np.abs(y), dtype=np.float64))
        rows.append(dict(constituent=code, model="neural_"+name, seed=seed,
            data_split="A1_validation_2015_2019", panel="all" if panel is None else panel,
            stations=int(np.unique(records["station"][take]).size), samples=int(take.sum()),
            mae=float(np.mean(np.abs(error))), rmse=float(math.sqrt(mse)), mse=mse,
            persistence_mse=ref, mse_skill=(1-mse/ref if ref > 0 else None),
            wmape_pct=(100*float(np.abs(error).sum())/denom if code not in ("TEMP","pH") and denom > 0 else None)))
    return rows

def csv_write(path, rows):
    require(rows, "No result rows")
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def fit(args):
    code, name, seed = args.constituent, args.model, args.seed
    out = Path(args.out)
    require(code in CORE and name in MODELS and seed in SEEDS, "Unknown fixed experiment")
    require(not (out / "summary.json").exists(), "Output is already complete; refusing overwrite")
    if out.exists():
        require(args.resume and (out / "last.pt").is_file(), "Existing partial output needs --resume")
    else: out.mkdir(parents=True, mode=0o700)
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(8, max(1, args.cpus)))
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    arrays, spec, dataset_hash = dataset_load(args.features, code)
    xtr,xva = arrays["train_x.npy"],arrays["validation_x.npy"]
    tr,va = arrays["train_records.npy"],arrays["validation_records.npy"]
    ytr = np.asarray((tr["y"]-tr["minimum"])/tr["scale"], dtype=np.float32)
    yva = np.asarray((va["y"]-va["minimum"])/va["scale"], dtype=np.float64)
    require(np.isfinite(ytr).all() and np.isfinite(yva).all(), "Nonfinite normalized targets")
    model = model_make(name)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"])
    identity = dict(version=VERSION, code=code, architecture=name, seed=seed,
                    features_sha256=dataset_hash, config=CFG)
    start, bad, best = 1, 0, math.inf
    if args.resume:
        saved = checkpoint_load(out / "last.pt")
        require(saved["identity"] == identity and saved["next_epoch"] >= 2, "Resume lineage mismatch")
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        start,bad,best = int(saved["next_epoch"]),int(saved["patience_used"]),float(saved["best_validation_mse"])
        print("NEURAL_RESUMED", code, name, seed, start, flush=True)
    else:
        checkpoint(out / "initial.pt", {"identity":identity, "model":model.state_dict()})
    meta = dict(identity=identity, training_rows=len(tr), validation_rows=len(va),
                train_key_sha256=sample_key_digest(tr), validation_key_sha256=sample_key_digest(va),
                trainable_parameters=params, cpu_threads=torch.get_num_threads())
    json_atomic(out / "experiment.json", meta)
    print("NEURAL_FIT_START", json.dumps({"constituent":code, "model":name,"seed":seed,
        "train_rows":len(tr),"validation_rows":len(va),"params":params,"epoch_start":start}), flush=True)
    total_fit_seconds=0.; epochs_completed=start-1
    with (out / "epochs.jsonl").open("a", buffering=1) as history:
        for epoch in range(start, CFG["maximum_epochs"]+1):
            t0=time.perf_counter(); model.train()
            order=np.random.default_rng(seed*100000+epoch).permutation(len(tr))
            seen=0; weighted_sse=0.
            for j in range(0,len(order),CFG["batch_size"]):
                idx=order[j:j+CFG["batch_size"]]
                xx=torch.from_numpy(np.asarray(xtr[idx], dtype=np.float32))
                yy=torch.from_numpy(ytr[idx])
                optimizer.zero_grad(set_to_none=True)
                pred=model(xx); loss=F.mse_loss(pred,yy)
                require(bool(torch.isfinite(loss)), "Nonfinite training loss")
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
                weighted_sse += float(loss.detach())*len(idx); seen+=len(idx)
            require(seen==len(tr),"Not all training rows processed")
            val_mse, _ = eval_model(model,xva,yva)
            elapsed=time.perf_counter()-t0; total_fit_seconds+=elapsed
            improved=val_mse < best - CFG["min_delta"]
            if improved:
                best=val_mse; bad=0
                checkpoint(out / "best.pt", {"identity":identity,"model":model.state_dict(),
                    "epoch":epoch,"validation_mse":float(best)})
            else: bad+=1
            checkpoint(out / "last.pt", {"identity":identity,"model":model.state_dict(),
                "optimizer":optimizer.state_dict(),"next_epoch":epoch+1,
                "patience_used":bad,"best_validation_mse":float(best)})
            history.write(json.dumps(dict(epoch=epoch,training_mse=weighted_sse/seen,
                validation_mse=val_mse,training_cells=seen,validation_cells=len(va),
                seconds=elapsed,best_mse=best,patience_used=bad)) + "\n")
            epochs_completed=epoch
            print("NEURAL_EPOCH",json.dumps({"code":code,"model":name,"seed":seed,
                "epoch":epoch,"training_cells":seen,"val_mse":val_mse,"best":best,
                "patience_used":bad,"seconds":round(elapsed,2)}),flush=True)
            if bad >= CFG["patience"]: break
    final = checkpoint_load(out / "best.pt")
    require(final["identity"]==identity,"Wrong selected best checkpoint")
    model.load_state_dict(final["model"])
    actual_mse, pred_normalized=eval_model(model,xva,yva,keep_predictions=True)
    require(abs(actual_mse-final["validation_mse"]) <= 1e-7, "Best checkpoint validation replay mismatch")
    physical = pred_normalized * va["scale"] + va["minimum"]
    report_rows=metric_rows(code,seed,name,physical,va["y"],va["persistence"],va)
    csv_write(out / "validation_metrics.csv",report_rows)
    np.savez_compressed(out / "validation_predictions.npz",
                        station=np.asarray(va["station"]),panel=np.asarray(va["panel"]),
                        target_week=np.asarray(va["target_week"]),y=np.asarray(va["y"]),prediction=physical)
    summary=dict(status="neural_baseline_validation_complete",version=VERSION,
                 constituent=code,model=name,seed=seed,
                 training_rows=len(tr),validation_rows=len(va),training_full_each_epoch=True,
                 input_features=26,validation_key_sha256=meta["validation_key_sha256"],
                 best_epoch=final["epoch"],completed_epochs=epochs_completed,
                 best_validation_mse=best,trainable_parameters=params,fit_seconds=total_fit_seconds,
                 stopping_reason="validation_patience" if bad>=CFG["patience"] else "epoch_cap",
                 test_evaluation=False,checkpoint_replay_verified=True,
                 artifact_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="summary.json"})
    json_atomic(out / "summary.json",summary)
    print("NEURAL_FIT_COMPLETE",json.dumps({"code":code,"model":name,"seed":seed,
        "best_epoch":final["epoch"],"completed_epochs":epochs_completed,
        "validation_mse":best,"full_train_rows":len(tr)}),flush=True)

def preflight(args):
    torch.set_num_threads(2)
    for model in MODELS:
        obj = model_make(model)
        fake=torch.randn(4,26); truth=torch.randn(4)
        pred=obj(fake)
        require(pred.shape==(4,) and bool(torch.isfinite(pred).all()), "Invalid forward for "+model)
        loss=F.mse_loss(pred,truth); loss.backward()
        require(any(p.grad is not None for p in obj.parameters()), "No gradient for "+model)
    # Verify at least one *actual* full-data constituent but don't train a full epoch.
    arrays, spec, manifest_sha=dataset_load(args.features,"TEMP")
    require(len(arrays["train_records.npy"])>=1 and len(arrays["validation_records.npy"])>=1,
            "Empty preflight dataset")
    print("NEURAL_PREFLIGHT_OK",json.dumps({"architectures":list(MODELS),
        "seeds":list(SEEDS),"TEMP_training_rows":spec["training_rows"],
        "feature_manifest_sha256":manifest_sha,"torch":torch.__version__}),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("preflight");a.add_argument("--features",required=True)
    b=sub.add_parser("fit")
    b.add_argument("--features",required=True);b.add_argument("--out",required=True)
    b.add_argument("--constituent",choices=CORE,required=True)
    b.add_argument("--model",choices=MODELS,required=True)
    b.add_argument("--seed",type=int,choices=SEEDS,required=True)
    b.add_argument("--cpus",type=int,default=8);b.add_argument("--resume",action="store_true")
    args=p.parse_args()
    require(os.environ.get("SLURM_JOB_ID","").isdigit() and
            os.environ.get("SLURMD_NODENAME","") and
            not os.environ["SLURMD_NODENAME"].lower().startswith(("login","logon")),
            "This program must run inside a Slurm compute allocation")
    if args.command=="preflight":preflight(args)
    else:fit(args)
if __name__=="__main__":main()