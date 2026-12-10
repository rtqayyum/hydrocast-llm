import csv, hashlib, importlib.util, json, subprocess, sys, tempfile
from pathlib import Path
m_path=Path('/mnt/data/table_recovery/paper_tables_v2.py')
spec=importlib.util.spec_from_file_location('pt',m_path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as td:
    root=Path(td); path=root/'paper_table_validation_overall.csv'
    fieldnames=['constituent','model','data_split','samples','mae','rmse','mse','persistence_mse','mse_skill','wmape_pct']
    rows=[]
    for c in m.CORE:
        for method in m.CLASSICAL_NAMES:
            old=method in ('persistence','training_station_median','ridge_pooled','random_forest_pooled')
            rows.append(dict(constituent=c,model=method,data_split='' if old else 'A1_validation_2015_2019',samples='37513' if c!='TN' else '37516',mae='1',rmse='2',mse='4',persistence_mse='5',mse_skill='0.2',wmape_pct='' if c in ('TEMP','pH') else '5'))
    def write():
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(rows)
        (root/'summary.json').write_text(json.dumps(dict(status='paper_baseline_validation_tables_ready',test_evaluation=False,legacy_ridge_rf_median_persistence_merged=True,train_rows=2494605,validation_rows=375133,constituents=list(m.CORE),artifacts={path.name:hashlib.sha256(path.read_bytes()).hexdigest()})))
    write()
    parsed=m.classical_read(path)
    assert len(parsed)==90 and all(x['data_split']=='A1_validation_2015_2019' for x in parsed)
    # Original data files are unchanged by in-memory legacy normalization.
    assert sum(x['data_split']=='' for x in rows)==40
    target=root/'rendered'
    subprocess.run([sys.executable,str(m_path),'--classical',str(path),'--out',str(target)],check=True,capture_output=True,text=True)
    assert (target/'report_manifest.json').is_file() and (target/'paper_table_part_1.html').is_file()
    assert '—' in (target/'paper_table_part_1.html').read_text()
    # Fail safely on invalid explicit split (even if summary digest updated).
    rows[0]['data_split']='INCORRECT';write()
    try:m.classical_read(path)
    except RuntimeError as e:assert 'Wrong explicit classical split' in str(e)
    else:raise AssertionError('incorrect split passed')
    rows[0]['data_split']=''
    # Fail safely if a new model has no split.
    next(x for x in rows if x['model']=='ols_pooled')['data_split']='';write()
    try:m.classical_read(path)
    except RuntimeError as e:assert 'Unregistered blank classical split' in str(e)
    else:raise AssertionError('new model blank split passed')
    print('TABLE_REPORT_V2_SYNTHETIC_TESTS_PASSED')