"""HydroCast A1 paper-style tables from MEASURED classical and neural CSVs.

Never invent neural performance, use validation only, and keep target units distinct.
Runs in a Slurm compute allocation. Outputs CSV, LaTeX and self-contained HTML.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import statistics

CORE = ("TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN")
NEURAL = ("LSTM", "GRU", "TemporalCNN", "TransformerEncoder", "MLP", "DLinearStyle")
SEEDS = (42,123,2026)
METRICS = ("mae","rmse","wmape_pct")
LABELS = {"mae":"MAE", "rmse":"RMSE", "mse_skill":"MSE skill ↑", "wmape_pct":"WMAPE"}
CLASSICAL_NAMES = {"persistence":"Persistence", "training_station_median":"Station median",
   "historical_average_12":"Historical mean (12 bins)", "arima_100_conditional_ls":"AR(1), conditional LS",
   "ols_pooled":"OLS", "ridge_pooled":"Ridge", "linear_svr_pooled":"Linear SVR",
   "random_forest_pooled":"Random Forest", "hist_gradient_boosting_pooled":"Hist. Gradient Boosting"}

def require(ok, why):
    if not ok: raise RuntimeError(why)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for c in iter(lambda:f.read(4*1024**2),b""): h.update(c)
    return h.hexdigest()

def readcsv(path):
    with Path(path).open(newline="") as f: return list(csv.DictReader(f))

def writecsv(path,rows):
    require(bool(rows),"Empty table")
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def val_num(row,field):
    if row.get(field) in (None,""): return None
    x=float(row[field]);require(math.isfinite(x),"Invalid number "+field)
    return x

def label(model): return CLASSICAL_NAMES.get(model,model.replace("neural_","Neural: "))

def classical_read(path):
    """Read the mixed-generation, already key-matched A1 classical CSV.

    Legacy Ridge/RF/persistence/median rows predate the explicit data_split
    column. The original baseline report verified equality of station,
    panel, target_week and truth keys before merging these rows. Never silently
    accept missing provenance on newly trained methods or a changed CSV.
    """
    path = Path(path)
    manifest = json.loads((path.parent / "summary.json").read_text())
    require(manifest.get("status") == "paper_baseline_validation_tables_ready"
            and manifest.get("test_evaluation") is False
            and manifest.get("legacy_ridge_rf_median_persistence_merged") is True,
            "Wrong/unverified A1 classical report manifest")
    require(int(manifest.get("train_rows", -1)) == 2494605 and
            int(manifest.get("validation_rows", -1)) == 375133 and
            manifest.get("constituents") == list(CORE),
            "Wrong classical population/constituent register")
    require(manifest.get("artifacts", {}).get(path.name) == sha(path),
            "Classical table checksum mismatch")
    rows = readcsv(path)
    require(len(rows) == len(CORE) * len(CLASSICAL_NAMES),
            "Unexpected classical method x constituent row count")
    legacy = {"persistence", "training_station_median",
              "ridge_pooled", "random_forest_pooled"}
    seen = set()
    for r in rows:
        code, model = r.get("constituent"), r.get("model")
        require(code in CORE and model in CLASSICAL_NAMES,
                "Unknown classical constituent/method")
        key = (code, model)
        require(key not in seen, "Duplicate classical comparison row: " + str(key))
        seen.add(key)
        split = r.get("data_split", "")
        if not split:
            require(model in legacy, "Unregistered blank classical split: " + str(key))
            r["data_split"] = "A1_validation_2015_2019"
        else:
            require(split == "A1_validation_2015_2019",
                    "Wrong explicit classical split: " + str(key))
        require(int(r["samples"]) > 0, "Empty classical validation")
        for field in ("mae", "rmse", "mse", "persistence_mse"):
            require(val_num(r, field) is not None,
                    "Missing classical metric: " + str((key, field)))
    for code in CORE:
        expected = {(code, method) for method in CLASSICAL_NAMES}
        require(expected.issubset(seen), "Missing classical method for " + code)
        same = [r for r in rows if r["constituent"] == code]
        n = {int(r["samples"]) for r in same}
        require(len(n) == 1, "Legacy/new validation sample count differs: " + code)
        ref = [float(r["persistence_mse"]) for r in same]
        require(all(math.isclose(ref[0],v,rel_tol=1e-9,abs_tol=1e-10)
                    for v in ref),
                "Legacy/new persistence denominator differs: " + code)
    require(sum(int(r["samples"]) for r in rows
                if r["model"] == "ols_pooled") == 375133,
            "A1 classical validation total mismatch")
    return rows

def neural_read(run,features):
    import numpy as np
    from neural_baselines import sample_key_digest,SCHEMA
    source=Path(features)
    manifest=json.loads((source/"summary.json").read_text())
    require(manifest["status"]=="baseline_features_complete","Wrong features manifest")
    overall=[]; panel=[]
    for c in CORE:
        file=source/c/"validation_records.npy"
        require(sha(file)==json.loads((source/c/"summary.json").read_text())["output_hashes"]["validation_records.npy"],
                "Changed validation input: "+c)
        records=np.load(file,mmap_mode="r",allow_pickle=False)
        require(records.dtype==SCHEMA,"Unexpected record schema")
        fingerprint=sample_key_digest(records)
        for name in NEURAL:
            for seed in SEEDS:
                path=Path(run)/c/name/str(seed)
                spec=json.loads((path/"summary.json").read_text())
                require(spec["status"]=="neural_baseline_validation_complete" and
                        spec["constituent"]==c and spec["model"]==name and spec["seed"]==seed,
                        "Incomplete/wrong neural fit: "+str(path))
                require(spec["test_evaluation"] is False and
                        spec["validation_key_sha256"]==fingerprint and
                        int(spec["validation_rows"])==len(records),"Validation identity differs: "+str(path))
                for filename in ("validation_metrics.csv","validation_predictions.npz","best.pt"):
                    require(sha(path/filename)==spec["artifact_hashes"][filename],"Changed neural artifact: "+str(path/filename))
                rows=readcsv(path/"validation_metrics.csv")
                require(rows and len(rows)==len(np.unique(records["panel"]))+1,
                        "Incomplete per-panel metrics: "+str(path))
                main=[r for r in rows if r["panel"]=="all"]
                require(len(main)==1 and int(main[0]["samples"])==len(records),"Wrong model coverage")
                overall.extend(main)
                panel.extend(r for r in rows if r["panel"]!="all")
    return overall,panel

def aggregate(classical,neural):
    grouped={}
    for r in classical+neural:
        key=(r["constituent"],r["model"])
        grouped.setdefault(key,[]).append(r)
    out=[]
    for (c,m), rows in sorted(grouped.items(),key=lambda kv:(CORE.index(kv[0][0]),kv[0][1])):
        require(len(rows)==(3 if m.startswith("neural_") else 1),"Unexpected replicate count for "+str((c,m)))
        n={int(r["samples"]) for r in rows}
        require(len(n)==1,"Different validation sample counts across seeds")
        vals={field:[val_num(r,field) for r in rows] for field in ("mae","rmse","mse","mse_skill","wmape_pct")}
        row=dict(constituent=c,model=m,method_label=label(m),model_family=("Neural" if m.startswith("neural_") else "Classical"),
                 validation_samples=next(iter(n)),replicates=len(rows),
                 label_partition="A1 validation (2015–2019), not held-out test")
        for field, x in vals.items():
            usable=[v for v in x if v is not None]
            row[field+"_mean"]=sum(usable)/len(usable) if usable else ""
            row[field+"_sd"]=statistics.stdev(usable) if len(usable)>1 else ""
        out.append(row)
    return out

def fmt(x,field):
    if x in (None,""):return "—"
    number=float(x)
    if field=="mse_skill":return f"{100*number:.1f}%"
    if field=="wmape_pct":return f"{number:.1f}%"
    if abs(number)>=1000:return f"{number:,.1f}"
    if abs(number)>=10:return f"{number:.2f}"
    if abs(number)>=1:return f"{number:.3f}"
    if number==0:return "0"
    if abs(number)<0.0001:return f"{number:.2e}"
    return f"{number:.5f}"

def tex_escape(s):
    for a,b in [("\\",r"\textbackslash{}"),("&",r"\&"),("%",r"\%"),("_",r"\_"),("#",r"\#"),("{",r"\{"),("}",r"\}")]: s=s.replace(a,b)
    return s

def render_one(rows, group, out_prefix):
    rows=[r for r in rows if r["constituent"] in group]
    methods=list(dict.fromkeys(r["model"] for r in rows))
    # Stable groups with classical first, then neural.
    methods.sort(key=lambda m:(0 if m in CLASSICAL_NAMES else 1,
        list(CLASSICAL_NAMES).index(m) if m in CLASSICAL_NAMES else (list(NEURAL).index(m[7:]) if m.startswith("neural_") else 99)))
    by={(r["constituent"],r["model"]):r for r in rows}
    best={}
    for c in group:
        for metric in METRICS:
            available=[r[metric+"_mean"] for r in rows if r["constituent"]==c and r[metric+"_mean"]!=""]
            best[(c,metric)]=(max(available) if metric=="mse_skill" else min(available)) if available else None
    def content(c,m,metric):
        row=by.get((c,m))
        if row is None or row[metric+"_mean"]=="": return "—",False
        v=row[metric+"_mean"]
        return fmt(v,metric),math.isclose(float(v),float(best[c,metric]),rel_tol=1e-12,abs_tol=1e-14)
    page=[]
    page.append('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>HydroCast A1 validation</title>')
    page.append('''<style>body{font:15px Georgia,serif;color:#162c35;max-width:1320px;margin:2rem auto;padding:0 1rem}h1{font-size:1.45rem}small{color:#536a70}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:12px}th,td{padding:8px 6px;border-bottom:1px solid #ccd5d8;text-align:right}th{background:#e5e9de;color:#1c3539}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#fff}thead th:first-child{background:#e5e9de}tr.separator td{border-top:3px solid #526b66}strong{color:#133c3c}.wrap{overflow-x:auto;border:1px solid #ccd5d8}footer{margin-top:1rem;color:#536a70} @media print{body{margin:.5in}table{font-size:9px}th,td{padding:3px}.wrap{overflow:visible}}</style>''')
    page.append('</head><body><h1>HydroCast-LLM | Forecasting benchmark — A1 development validation</h1>')
    page.append('<p><small>Measured A1 2015–2019 validation only; best values bolded within displayed models. Per-constituent physical units; RMSE cannot be averaged across constituents. Neural entries show 3-seed means, when available. No protected test results.</small></p><div class="wrap"><table><thead><tr><th rowspan="2">Method</th>')
    for c in group:page.append(f'<th colspan="3">{html.escape(c)}</th>')
    page.append('</tr><tr>')
    for c in group:
        for metric in METRICS: page.append('<th>'+html.escape(LABELS[metric])+'</th>')
    page.append('</tr></thead><tbody>')
    old_family=None
    for m in methods:
        family="Neural" if m.startswith("neural_") else "Classical"
        page.append('<tr class="separator">' if old_family != family else '<tr>')
        old_family=family
        page.append(f'<td>{html.escape(label(m))}</td>')
        for c in group:
            for metric in METRICS:
                value,winner=content(c,m,metric)
                page.append('<td>'+('<strong>'+value+'</strong>' if winner else value)+'</td>')
        page.append('</tr>')
    page.append('</tbody></table></div><footer>MAE, RMSE and WMAPE lower is better where defined; MSE skill higher is better (relative to persistence). DLinearStyle is an explicitly labeled adaptation, not a claim of exact DLinear reproduction. Source: immutable A1 development metrics.</footer></body></html>')
    Path(str(out_prefix)+'.html').write_text(''.join(page),encoding='utf-8')
    # LaTex booktabs format with independent original table structure.
    tex=[r'\begin{sidewaystable}[p]',r'\centering',r'\scriptsize',
         r'\caption{Water-quality one-week forecasting on the frozen A1 development validation split. The best value among displayed methods for each constituent and metric is bold. The table contains no protected test results.}',
         r'\begin{tabular}{l'+'rrr'*len(group)+'}',r'\toprule']
    tex.append('Method & '+' & '.join(r'\multicolumn{3}{c}{'+tex_escape(c)+'}' for c in group)+r' \\')
    tex.append(r'\cmidrule(lr){2-'+str(1+3*len(group))+'}')
    tex.append(' & '+' & '.join([' & '.join(tex_escape(LABELS[m]) for m in METRICS)]*len(group))+r' \\')
    tex.append(r'\midrule')
    old_family=None
    for m in methods:
        family="Neural" if m.startswith('neural_') else "Classical"
        if old_family is not None and family!=old_family:tex.append(r'\midrule')
        old_family=family
        entries=[tex_escape(label(m))]
        for c in group:
            for metric in METRICS:
                val,winner=content(c,m,metric)
                v=tex_escape(val)
                entries.append(r'\textbf{'+v+'}' if winner else v)
        tex.append(' & '.join(entries)+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular}',
        r'\par\vspace{3pt}\footnotesize MSE skill $=1-\mathrm{MSE}/\mathrm{MSE}_{persistence}$. Neural entries are three-seed averages where available.',
        r'\end{sidewaystable}'])
    Path(str(out_prefix)+'.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classical',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--neural-run')
    p.add_argument('--features')
    args=p.parse_args()
    require(bool(args.neural_run)==bool(args.features),"Neural reporting requires --features")
    out=Path(args.out);require(not out.exists(),"Refusing overwrite of report directory")
    classical=classical_read(Path(args.classical))
    neural,panel=([],[])
    if args.neural_run:
        neural,panel=neural_read(Path(args.neural_run),Path(args.features))
    rows=aggregate(classical,neural)
    out.mkdir(parents=True,mode=0o700)
    writecsv(out/'paper_table_a1_validation_all.csv',rows)
    writecsv(out/'paper_table_a1_validation_seed_level.csv',classical+neural)
    if panel:writecsv(out/'neural_validation_by_panel.csv',panel)
    for i,group in enumerate([CORE[:5],CORE[5:]]):
        render_one(rows,group,out/f'paper_table_part_{i+1}')
    global METRICS
    METRICS=("mae","rmse","mse_skill")
    for i,group in enumerate([CORE[:5],CORE[5:]]):
        render_one(rows,group,out/f'paper_table_skill_supplement_part_{i+1}')
    meta=dict(status="manuscript_tables_ready",data_split="A1_validation_2015_2019",
         test_evaluation=False,neural_complete=bool(args.neural_run),
         classical_methods=sorted({r['model'] for r in classical}),
         neural_methods=sorted({r['model'] for r in neural}),
         methods_total=len(set(r['model'] for r in classical+neural)),
         constituents=list(CORE),rows=len(rows),
         artifact_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    (out/'report_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('PAPER_TABLES_READY',json.dumps(meta),flush=True)

if __name__=='__main__':main()