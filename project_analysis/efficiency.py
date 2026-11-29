"""Measure warm end-to-end CPU inference; no model fitting."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT))
from preprocessing import FEATURES


def measure(path):
    batch = pd.read_csv(ROOT/'final_csv/validation_T2h.csv',usecols=FEATURES,nrows=2048)[FEATURES]
    pipeline = joblib.load(path)
    pipeline.predict_proba(batch)
    samples = []
    for _ in range(7):
        start = perf_counter()
        p = pipeline.predict_proba(batch)
        samples.append(1000*(perf_counter()-start))
    assert len(p)==2048 and np.isfinite(p).all()
    print(json.dumps(samples))


def collect(legacy):
    records=[]
    for path in sorted((ROOT/'results').glob('*/model.joblib')):
        settings=json.loads((path.parent/'settings.json').read_text())
        py=legacy if settings['package_versions']['scikit-learn']=='1.6.1' else sys.executable
        raw=subprocess.check_output([py,'-I',str(Path(__file__).resolve()),'--model',str(path)],text=True)
        times=json.loads(raw.strip().splitlines()[-1])
        ev=pd.read_csv(path.parent/'evaluation.csv')
        duration='seconds' if 'seconds' in ev else 'runtime_seconds'
        records.append(dict(model=path.parent.name,fold3_s=ev.loc[ev.fold==3,duration].median(),
                            fold4_s=ev.loc[ev.fold==4,duration].median(),refit_s=settings.get('refit_seconds'),
                            size_mib=path.stat().st_size/2**20,median_ms=np.median(times),
                            p25_ms=np.percentile(times,25),p75_ms=np.percentile(times,75),ap=ev.ap.mean()))
    pd.DataFrame(records).to_csv(HERE/'efficiency.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path)
    parser.add_argument('--legacy-python')
    args=parser.parse_args()
    if args.model:
        measure(args.model)
    else:
        collect(args.legacy_python)
