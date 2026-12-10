"""Read-only A1 comparison: 9 classical methods, 6 neural methods, and GPU S2.

No model fitting, model deserialization, new inference, or protected-test scoring.
All metrics are recomputed from saved predictions on identical station/panel/week
and observed-target keys. Run main through Slurm; functions are locally testable.
"""
from __future__ import annotations
import argparse
import csv
from datetime import date
import hashlib
import html
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np

CORE = ('TEMP', 'EC', 'pH', 'DO', 'NO3N', 'NO2N', 'TP', 'TRP', 'TSS', 'TN')
SEEDS = (42, 123, 2026)
NEURAL = ('LSTM', 'GRU', 'TemporalCNN', 'TransformerEncoder', 'MLP', 'DLinearStyle')
CLASSICAL = {
    'persistence': 'Persistence', 'training_station_median': 'Station median',
    'historical_average_12': 'Historical average', 'arima_100_conditional_ls': 'AR(1), conditional LS',
    'ols_pooled': 'OLS', 'ridge_pooled': 'Ridge', 'linear_svr_pooled': 'Linear SVR',
    'random_forest_pooled': 'Random Forest', 'hist_gradient_boosting_pooled': 'Histogram gradient boosting',
}
LEGACY = ('persistence', 'training_station_median', 'ridge_pooled', 'random_forest_pooled')
METHODS = tuple(CLASSICAL) + tuple('neural_' + n for n in NEURAL) + ('HydroCast_S2',)
METRICS = ('mse', 'rmse', 'mae', 'wmape_pct', 'persistence_mse', 'mse_skill')
DISPLAY_METRICS = ('mse', 'rmse', 'mae', 'wmape_pct')
KEYS = ('station', 'panel', 'target_week')
NTRAIN, NVAL = 2494605, 375133
INPUT_HASHES = {}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def checked(path, expected=None):
    p = Path(path)
    require(p.is_file(), 'Missing input: ' + str(p))
    digest = sha(p)
    if expected is not None:
        require(digest == expected, 'Checksum mismatch: ' + str(p))
    previous = INPUT_HASHES.setdefault(str(p.resolve()), digest)
    require(previous == digest, 'Input changed during reporting: ' + str(p))
    return p


def load(path, expected=None):
    return json.loads(checked(path, expected).read_text())


def rows(path, expected=None):
    with checked(path, expected).open(newline='') as f:
        return list(csv.DictReader(f))


def sorted_order(record):
    n = len(record['station'])
    require(n > 0 and all(len(record[k]) == n for k in KEYS + ('y',)), 'Incomplete prediction keys')
    for k in KEYS:
        require(np.asarray(record[k]).dtype.kind in 'iu', 'Non-integer target key: ' + k)
    order = np.lexsort(tuple(np.asarray(record[k]) for k in reversed(KEYS)))
    if n > 1:
        duplicate = np.ones(n - 1, dtype=bool)
        for k in KEYS:
            a = np.asarray(record[k])[order]
            duplicate &= a[1:] == a[:-1]
        require(not duplicate.any(), 'Duplicate station/panel/target-week key')
    require(np.isfinite(record['y']).all(), 'Nonfinite observed target')
    return order


def align(record, reference):
    order = sorted_order(record)
    require(len(order) == len(reference['station']), 'Validation population length differs')
    for field in KEYS + ('y',):
        require(np.array_equal(np.asarray(record[field])[order], reference[field]),
                'Validation key/target mismatch: ' + field)
    return order


def metrics(y, prediction, persistence, code):
    y, prediction, persistence = (np.asarray(a, dtype=np.float64) for a in (y, prediction, persistence))
    require(y.ndim == 1 and y.size and y.shape == prediction.shape == persistence.shape,
            'Wrong prediction shape')
    require(all(np.isfinite(a).all() for a in (y, prediction, persistence)), 'Nonfinite prediction')
    e, ref = prediction - y, persistence - y
    mse, ref_mse = float(np.mean(e * e)), float(np.mean(ref * ref))
    denom = float(np.abs(y).sum())
    return dict(samples=len(y), mae=float(np.abs(e).mean()), rmse=math.sqrt(mse), mse=mse,
                persistence_mse=ref_mse, mse_skill=1 - mse / ref_mse if ref_mse > 0 else None,
                wmape_pct=100 * float(np.abs(e).sum()) / denom
                if code not in ('TEMP', 'pH') and denom > 0 else None)


def verify_metrics(actual, saved):
    require(int(saved['samples']) == actual['samples'], 'Saved metric sample count differs')
    for field in METRICS:
        value = saved.get(field)
        expected = None if value in (None, '') else float(value)
        if expected is None or actual[field] is None:
            require(expected is None and actual[field] is None, 'Undefined metric differs: ' + field)
        else:
            require(math.isfinite(expected) and math.isclose(actual[field], expected, rel_tol=1e-8, abs_tol=1e-12),
                    'Recomputed/saved metric differs: ' + field)


def key_digest(records):
    a = np.empty(len(records), dtype=[('station', '<i4'), ('panel', '<i4'),
                                      ('target_week', '<i4'), ('y', '<f8')])
    for field in a.dtype.names:
        a[field] = records[field]
    return hashlib.sha256(a.tobytes()).hexdigest()


def add_result(all_rows, code, model, seed, prediction, reference, saved, selected_epoch=None):
    measured = metrics(reference['y'], prediction, reference['persistence'], code)
    verify_metrics(measured, saved)
    all_rows.append(dict(constituent=code, model=model, seed=seed,
                         selected_epoch=selected_epoch, **measured))


def aggregate(results):
    table = []
    for model in METHODS:
        for code in CORE:
            group = [r for r in results if r['model'] == model and r['constituent'] == code]
            count = 1 if model in CLASSICAL else 3
            require(len(group) == count, 'Incomplete method/constituent: ' + model + '/' + code)
            require({r['seed'] for r in group} == ({42} if count == 1 else set(SEEDS)), 'Wrong/duplicate seeds')
            require(len({r['samples'] for r in group}) == 1, 'Replicate populations differ')
            item = dict(constituent=code, model=model, samples=group[0]['samples'], replicates=count)
            for metric in METRICS:
                values = [r[metric] for r in group]
                require(all(v is None for v in values) or all(v is not None for v in values), 'Mixed defined metrics')
                item[metric + '_mean'] = statistics.mean(values) if values[0] is not None else None
                item[metric + '_sd'] = statistics.stdev(values) if count == 3 and values[0] is not None else None
            table.append(item)
    return table


def label(model):
    if model == 'HydroCast_S2':
        return 'HydroCast-LLM S2 (GPT-2)'
    return CLASSICAL.get(model, model.replace('neural_', ''))


def fmt(value):
    return 'N/A' if value is None else format(value, '.6g')


def writecsv(path, records):
    require(bool(records), 'Empty output table')
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def outputs(out, table, individual, selections):
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    writecsv(out / 'comparison_by_constituent.csv', table)
    writecsv(out / 'seed_metrics.csv', individual)
    writecsv(out / 's2_selected_checkpoints.csv', selections)
    by = {(r['model'], r['constituent']): r for r in table}
    ranks, best = [], {}
    for code in CORE:
        for metric in DISPLAY_METRICS:
            values = [(m, by[m, code][metric + '_mean']) for m in METHODS]
            values = [(m, v) for m, v in values if v is not None]
            if not values:
                continue
            lowest = min(v for _, v in values)
            best[code, metric] = {m for m, v in values if math.isclose(v, lowest, rel_tol=1e-12, abs_tol=0.0)}
            for m, v in values:
                rank = 1 + sum(w < v and not math.isclose(w, v, rel_tol=1e-12, abs_tol=0.0) for _, w in values)
                ranks.append(dict(constituent=code, metric=metric, rank=rank, model=m, mean=v,
                                  sd=by[m, code][metric + '_sd'], replicates=by[m, code]['replicates']))
    writecsv(out / 'rankings.csv', ranks)
    for metric in DISPLAY_METRICS + ('mse_skill',):
        wide = [dict(method=label(m), **{c: by[m, c][metric + '_mean'] for c in CORE}) for m in METHODS]
        writecsv(out / (metric + '_table.csv'), wide)
    note = ('A1 development validation (2015-2019), not held-out test. Physical-scale metrics: lower MSE/RMSE/MAE/WMAPE is better. '
            'Neural and S2 entries are means +/- sample SD across seeds 42, 123, 2026; not ensemble predictions or confidence intervals. '
            'Classical entries are one fitted instance or deterministic forecast. WMAPE is not reported for TEMP or pH. '
            'WMAPE is sum absolute errors / sum absolute observed targets x 100, not per-row MAPE; an all-zero denominator is undefined. '
            'MSE uses squared constituent units; MAE and RMSE use original units. '
            'Scores pool observations within each constituent, not equal-weight regions. '
            'Do not average raw errors across constituents with different units. Ranks are point estimates, not significance tests. '
            'Baseline models use station histories; S2 additionally uses station-tile context. Training budgets also differ. '
            'These differences must accompany any comparison; S1/S3 are intentionally excluded while their fits are ongoing.')
    text = ['HYDROCAST COMPLETE S2 / CLASSICAL / NEURAL COMPARISON', note, '', 'BEST VALIDATION RMSE BY CONSTITUENT']
    for code in CORE:
        winners = ', '.join(label(m) for m in METHODS if m in best[code, 'rmse'])
        s2 = next(r for r in ranks if r['constituent'] == code and r['metric'] == 'rmse' and r['model'] == 'HydroCast_S2')
        minimum = min(by[m, code]['rmse_mean'] for m in METHODS)
        text.append(f'{code:5s} best={winners}; RMSE={fmt(minimum)}; S2={fmt(s2["mean"])}; S2 rank={s2["rank"]}/16')
    text += ['', 'FULL RMSE TABLE (three-seed means for neural and S2)',
             'Method'.ljust(30) + ''.join(c.rjust(12) for c in CORE)]
    for m in METHODS:
        text.append(label(m).ljust(30) + ''.join(fmt(by[m, c]['rmse_mean']).rjust(12) for c in CORE))
    text += ['', 'WINNERS BY EACH METRIC (MEAN ACROSS SEEDS FOR NEURAL/S2)']
    for code in CORE:
        text.append(code + ': ' + '; '.join(metric.upper() + '=' + (', '.join(label(m) for m in METHODS if m in best.get((code, metric), set())) or 'N/A') for metric in DISPLAY_METRICS))
    (out / 'comparison.txt').write_text('\n'.join(text) + '\n')
    document = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>HydroCast S2 benchmark</title>',
                '<style>body{font:14px Georgia,serif;margin:30px;color:#182c35}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:12px}th,td{padding:7px;border-bottom:1px solid #ccc;text-align:right}th{background:#e6eee9}th:first-child,td:first-child{text-align:left}strong{font-weight:800}.wrap{overflow-x:auto}p{max-width:1200px;line-height:1.5}@media print{table{font-size:8px}th,td{padding:3px}.wrap{overflow:visible}h2{break-before:page}}</style>',
                '<h1>HydroCast-LLM: measured S2 and baseline comparison</h1><p>' + html.escape(note) + '</p>']
    for part, group in enumerate((CORE[:5], CORE[5:]), 1):
        document.append(f'<h2>Table 1, part {part}</h2><div class="wrap"><table><thead><tr><th rowspan="2">Method</th>')
        document.extend('<th colspan="4">' + c + '</th>' for c in group)
        document.append('</tr><tr>' + '<th>MSE</th><th>RMSE</th><th>MAE</th><th>WMAPE %</th>' * len(group) + '</tr></thead><tbody>')
        for m in METHODS:
            document.append('<tr><td>' + html.escape(label(m)) + '</td>')
            for c in group:
                for metric in DISPLAY_METRICS:
                    r = by[m, c]
                    value = fmt(r[metric + '_mean'])
                    if r[metric + '_sd'] is not None:
                        value += ' ± ' + fmt(r[metric + '_sd'])
                    if m in best.get((c, metric), set()):
                        value = '<strong>' + value + '</strong>'
                    document.append('<td>' + value + '</td>')
            document.append('</tr>')
        document.append('</tbody></table></div>')
    document.append('<p>Bold: lowest mean within the 16 displayed methods. Full precision is retained in CSV outputs.</p></html>')
    (out / 'comparison.html').write_text(''.join(document), encoding='utf-8')
    print('\n'.join(text), flush=True)
    return note


def run(root, gpu, neural, classical, out):
    INPUT_HASHES.clear()
    root, gpu, neural, classical, out = map(Path, (root, gpu, neural, classical, out))
    require(not out.exists(), 'Refusing to overwrite an existing comparison: ' + str(out))
    prepared = root / 'results/reference_gpt2_water_3129357'
    ready = load(prepared / 'preparation_complete.json')
    original = load(prepared / 'dataset.json', ready['dataset_sha256'])
    baseline = Path(original['baseline'])
    features = baseline / 'features'
    feature_manifest = load(features / 'summary.json')
    require(feature_manifest['status'] == 'baseline_features_complete' and
            feature_manifest['query_targets_materialized'] is False and
            feature_manifest['training_rows'] == NTRAIN and feature_manifest['validation_rows'] == NVAL,
            'Unexpected feature population/split')
    cm = load(classical / 'summary.json')
    require(cm['status'] == 'paper_baseline_validation_tables_ready' and cm['test_evaluation'] is False and
            cm['legacy_ridge_rf_median_persistence_merged'] is True and
            cm['train_rows'] == NTRAIN and cm['validation_rows'] == NVAL, 'Classical manifest mismatch')
    saved_classical = rows(classical / 'paper_table_validation_overall.csv', cm['artifacts']['paper_table_validation_overall.csv'])
    cr = {(r['constituent'], r['model']): r for r in saved_classical}
    require(len(saved_classical) == len(cr) == 90 and set(cr) == {(c, m) for c in CORE for m in CLASSICAL}, 'Incomplete classical comparison')
    for (c, m), r in cr.items():
        require(r.get('data_split') == 'A1_validation_2015_2019' or
                (m in LEGACY and not r.get('data_split')), 'Unexpected classical split')
    references, result, train_total, val_total = {}, [], 0, 0
    for code in CORE:
        spec = load(features / code / 'summary.json', feature_manifest['output_hashes'][code + '/summary.json'])
        raw = np.load(checked(features / code / 'validation_records.npy', spec['output_hashes']['validation_records.npy']),
                      mmap_mode='r', allow_pickle=False)
        require(len(raw) == spec['validation_rows'] and np.all(raw['role'] == 2), 'Validation role/count mismatch')
        end = 3658 + 7 * raw['target_week'].astype(np.int64)
        cutoff = (date(2014, 12, 31) - date(1970, 1, 1)).days
        last = (date(2019, 12, 31) - date(1970, 1, 1)).days
        require(np.all((end - 6 > cutoff) & (end <= last)), 'Outside A1 validation calendar')
        order = sorted_order(raw)
        reference = {k: np.asarray(raw[k])[order] for k in KEYS + ('y', 'persistence')}
        references[code] = reference
        train_total += int(spec['training_rows']); val_total += len(raw)
        for folder, methods, field in ((baseline / 'models' / code, LEGACY, 'records'),
                                       (classical / code, tuple(m for m in CLASSICAL if m not in LEGACY), None)):
            manifest = load(folder / 'summary.json')
            expected_status = 'baseline_training_complete' if field else 'paper_baselines_complete'
            count_key = 'training_rows' if field else 'global_fitting_rows'
            require(manifest['status'] == expected_status and manifest['constituent'] == code and
                    int(manifest[count_key]) == int(spec['training_rows']) and
                    int(manifest['validation_rows']) == len(raw) and
                    manifest['test_evaluation'] is False, 'Wrong classical fit identity/coverage')
            with np.load(checked(folder / 'validation_predictions.npz', manifest['output_hashes']['validation_predictions.npz']), allow_pickle=False) as z:
                record = z[field] if field else z
                ix = align(record, reference)
                require(np.array_equal(np.asarray(record['persistence'])[ix], reference['persistence']), 'Persistence history mismatch')
                for m in methods:
                    require(np.asarray(z[m]).shape == (len(ix),), 'Wrong classical prediction shape')
                    add_result(result, code, m, 42, z[m][ix], reference, cr[code, m])
        for model in NEURAL:
            for seed in SEEDS:
                folder = neural / code / model / str(seed)
                manifest = load(folder / 'summary.json')
                require(manifest['status'] == 'neural_baseline_validation_complete' and
                        manifest['model'] == model and manifest['constituent'] == code and manifest['seed'] == seed and
                        manifest['test_evaluation'] is False and manifest['training_full_each_epoch'] is True and
                        manifest['training_rows'] == spec['training_rows'] and manifest['validation_rows'] == len(raw) and
                        manifest['validation_key_sha256'] == key_digest(raw), 'Neural experiment identity mismatch: ' + str(folder))
                checked(folder / 'best.pt', manifest['artifact_hashes']['best.pt'])
                reports = rows(folder / 'validation_metrics.csv', manifest['artifact_hashes']['validation_metrics.csv'])
                main = [r for r in reports if r['panel'] == 'all']
                require(len(main) == 1 and main[0]['data_split'] == 'A1_validation_2015_2019', 'Neural metric partition mismatch')
                with np.load(checked(folder / 'validation_predictions.npz', manifest['artifact_hashes']['validation_predictions.npz']), allow_pickle=False) as z:
                    ix = align(z, reference)
                    add_result(result, code, 'neural_' + model, seed, z['prediction'][ix], reference,
                               main[0], manifest['best_epoch'])
        print('MATCHED_BASELINES_READY', code, len(raw), 'validation targets', flush=True)
    require(train_total == NTRAIN and val_total == NVAL, 'Incomplete A1 population')
    gm = load(gpu / 'dataset.json')
    require(gm['training_cells'] == NTRAIN and gm['validation_cells'] == NVAL and gm['test_evaluation'] is False,
            'Wrong S2 dataset')
    policy_hash = sha(checked(gpu / 'policy.json', gm['policy_sha256']))
    selections = []
    for seed in SEEDS:
        folder = gpu / ('global_seed%d' % seed)
        manifest = load(folder / 'summary.json')
        require(manifest['status'] == 'neural_fit_complete' and manifest['identity']['seed'] == seed and
                manifest['identity']['mode'] == 'global' and manifest['identity']['panel'] is None and
                manifest['test_evaluation'] is False and manifest['development_query_scored'] is False and
                manifest['training_cells_per_epoch'] == NTRAIN and manifest['validation_cells'] == NVAL and
                manifest['identity']['dataset_sha256'] == sha(gpu / 'dataset.json') and
                manifest['identity']['policy_sha256'] == policy_hash, 'S2 not complete or wrong identity')
        checked(folder / 'best.pt', manifest['best_checkpoint_sha256'])
        archive = gpu / 'global_before_regional' / ('seed%d' % seed)
        am = load(archive / 'archive.json')
        require(am['seed'] == seed and am['regional_finetuning_applied'] is False and
                am['files']['best.pt'] == manifest['best_checkpoint_sha256'], 'Wrong preserved global parent')
        checked(archive / 'best.pt', manifest['best_checkpoint_sha256'])
        predictions = np.load(checked(folder / 'validation_predictions.npy', manifest['prediction_sha256']),
                              allow_pickle=False, mmap_mode='r')
        require(len(predictions) == NVAL and set(map(int, np.unique(predictions['constituent']))) == set(range(10)),
                'Incomplete S2 constituents/targets')
        stored = rows(folder / 'validation_metrics.csv')
        selections.append(dict(seed=seed, selected_epoch=manifest['selected_epoch'],
                               normalized_validation_mse=manifest['selected_validation_mse'],
                               best_checkpoint_sha256=manifest['best_checkpoint_sha256']))
        for number, code in enumerate(CORE):
            a = predictions[predictions['constituent'] == number]
            reference = references[code]; ix = align(a, reference)
            require(np.array_equal(a['persistence'][ix], reference['persistence']), 'S2 persistence differs')
            reported = [r for r in stored if r['mode'] == 'S2' and r['constituent'] == code and int(r['panel']) == -1]
            require(len(reported) == 1, 'Missing or duplicate S2 overall metric')
            add_result(result, code, 'HydroCast_S2', seed, a['prediction'][ix], reference,
                       reported[0], manifest['selected_epoch'])
        print('MATCHED_S2_READY', seed, 'selected_epoch', manifest['selected_epoch'], flush=True)
    require(len(result) == 300, 'Expected 90 classical + 180 neural + 30 S2 result rows')
    table = aggregate(result)
    note = outputs(out, table, result, selections)
    info = dict(status='s2_comparison_complete', validation_targets=NVAL, training_targets=NTRAIN,
                methods=16, constituents=10, neural_fits=180, s2_seeds=list(SEEDS),
                validation_target_keys_and_values_matched=True, saved_metrics_recomputed=True,
                existing_models_modified=False, new_training=False, new_inference=False, test_evaluation=False,
                metric_columns=list(DISPLAY_METRICS), wmape_excluded_constituents=['TEMP','pH'],
                s1_s3_excluded=True, interpretation=note, inputs=INPUT_HASHES,
                artifacts={p.name: sha(p) for p in out.iterdir() if p.is_file()})
    (out / 'comparison_manifest.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    print('S2_COMPARISON_COMPLETE', str(out), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.home() / 'hpc/hydrocast-llm')
    p.add_argument('--gpu-run', type=Path, default=Path.home() / 'hpc/hydrocast-llm-gpu/runs/gpu_3129800')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    require(os.environ.get('SLURM_JOB_ID', '').isdigit() and os.environ.get('SLURMD_NODENAME', '') and
            not os.environ['SLURMD_NODENAME'].lower().startswith(('login', 'logon')), 'Use a Slurm compute allocation')
    run(args.root, args.gpu_run, args.root / 'results/neural_baselines_3152350',
        args.root / 'results/paper_baselines_3152331', args.out)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('S2_COMPARISON_FAILED:', str(error), file=sys.stderr, flush=True)
        raise
