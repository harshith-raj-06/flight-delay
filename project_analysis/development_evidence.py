"""Reconstruct development-only calibration, separation and error profiles."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def run():
    d=pd.read_csv(ROOT/'final_csv/validation_T2h.csv').query("FlightDate >= '2025-10-13'").set_index('row_id',verify_integrity=True).sort_index()
    # Common label-blind tie order fixes a reproducible capacity allocation for overlap.
    d['tie']=np.random.default_rng(41).permutation(len(d))
    slices=pd.DataFrame(index=d.index)
    for key in ['Origin','Reporting_Airline','has_history_T2h','codes_known_T2h','wx_ts_T2h','wx_ra_T2h','wx_fg_T2h','wx_sn_T2h']:
        slices[key]=d[key].astype('string').fillna('Unknown')
    slices['visibility']=np.select([d.wx_vsby_T2h.isna(),d.wx_vsby_T2h<3],['Unknown','Below 3 mi'],default='3 mi or more')
    profile=[]; calibration=[]; scores=[]; overlap=[]
    calls={}
    for f in sorted((ROOT/'results').glob('*/predictions.parquet')):
        name=f.parent.name
        pred=pd.read_parquet(f)
        saved=pd.read_csv(f.parent/'evaluation.csv').set_index(['fold','seed'])
        assert set(zip(pred.fold,pred.seed))=={(k,s) for k in [3,4] for s in [11,23,42]}
        for (fold,seed),rows in pred.groupby(['fold','seed']):
            rows=rows.set_index('row_id',verify_integrity=True).sort_index()
            idx=d.index[(d.FlightDate<'2025-11-03')==(fold==3)]
            assert rows.index.equals(idx) and np.array_equal(rows.LATE,d.loc[idx,'LATE'])
            y=rows.LATE;p=rows.p_late
            assert p.between(0,1).all()
            metrics=saved.loc[fold,seed]
            assert np.isclose(metrics.ap,average_precision_score(y,p)) and np.isclose(metrics.roc_auc,roc_auc_score(y,p))
            scores.append([name,fold,seed,np.mean((p-y)**2)])
            order=rows.assign(tie=d.loc[idx,'tie']).sort_values(['p_late','tie'],ascending=[False,True]).index
            alerted=pd.Series(False,index=idx);alerted.loc[order[:int(np.ceil(len(y)*.1))]]=True
            calls.setdefault((fold,seed),{})[name]=alerted
            vals=pd.DataFrame({'n':1,'late':y,'fp':alerted*(1-y),'fn':(~alerted)*y,'tp':alerted*y,'risk':p},index=idx)
            weights=((p*10).astype(int)).clip(upper=9)
            for k,g in vals.groupby(weights):
                calibration.append([name,fold,seed,k,len(g),g.late.sum(),g.risk.sum()])
            for key in [*slices,'probability_band']:
                group=weights if key=='probability_band' else slices.loc[idx,key]
                for level,g in vals.groupby(group):
                    profile.append([name,fold,seed,key,level,len(g),int(g.late.sum()),int(g.fp.sum()),int(g.fn.sum()),int(g.tp.sum())])
    for (fold,seed),models in calls.items():
        a=pd.DataFrame(models);late=d.loc[a.index,'LATE'].eq(1);a=a[late]
        boosted=a[['xgboost','lightgbm','catboost']].any(axis=1)
        simple=a[['logistic_regression','decision_tree']].any(axis=1)
        overlap.append([fold,seed,len(a),int((~a.any(axis=1)).sum()),int((boosted&~simple).sum()),int((simple&~boosted).sum())])
    for name,rows,cols in [
        ('error_profiles',profile,'model fold seed feature value flights late fp fn tp'),
        ('error_overlap',overlap,'fold seed late missed_all boosters_only simple_only'),
        ('score_bins',calibration,'model fold seed bin flights late sum_probability'),
        ('brier',scores,'model fold seed brier')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(HERE/(name+'.csv'),index=False)

if __name__=='__main__':
    run()
