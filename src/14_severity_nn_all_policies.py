# Step 9. Mean/SD over seeds and paired Raw-vs-Binned comparisons.
# Outputs: summary.json
import json, numpy as np, pandas as pd
from scipy import stats
R=pd.DataFrame([json.loads(l) for l in open('runs.jsonl')])
C=json.load(open('classical_metrics.json'))
summ={}
for part in ['freq','sev']:
    summ[part]={}
    for k,v in C[part].items(): summ[part][k]=dict(test_dev=v['test_dev'],test_ae=v['test_ae'],sd=0.0)
    for model in ['ffnn','cann']:
        for feat in ['raw','bin']:
            r=R[(R.part==part)&(R.model==model)&(R.feat==feat)].sort_values('seed')
            name=f"{model.upper()}-{'Raw' if feat=='raw' else 'Binned'}"
            summ[part][name]=dict(test_dev=r.test_dev.mean(),sd=r.test_dev.std(ddof=1),min=r.test_dev.min(),max=r.test_dev.max(),
                test_ae=r.test_ae.mean(),ae_sd=r.test_ae.std(ddof=1),ae_min=r.test_ae.min(),ae_max=r.test_ae.max(),
                best_ep_mean=r.best_epoch.mean(),best_ep_min=int(r.best_epoch.min()),best_ep_max=int(r.best_epoch.max()),
                ep_run_max=int(r.epochs_run.max()),n=len(r),devs=r.test_dev.tolist(),aes=r.test_ae.tolist())
    # paired raw vs binned
    summ[part]['paired']={}
    for model in ['ffnn','cann']:
        a=R[(R.part==part)&(R.model==model)&(R.feat=='raw')].sort_values('seed').test_dev.values
        b=R[(R.part==part)&(R.model==model)&(R.feat=='bin')].sort_values('seed').test_dev.values
        dlt=b-a; t=stats.ttest_rel(b,a)
        summ[part]['paired'][model]=dict(mean_diff=dlt.mean(),sd_diff=dlt.std(ddof=1),n_bin_worse=int((dlt>0).sum()),p=float(t.pvalue),rel=float(dlt.mean()/a.mean()))
    # cann raw vs ffnn raw
    a=R[(R.part==part)&(R.model=='ffnn')&(R.feat=='raw')].sort_values('seed').test_dev.values
    b=R[(R.part==part)&(R.model=='cann')&(R.feat=='raw')].sort_values('seed').test_dev.values
    summ[part]['cannraw_vs_ffnnraw']=dict(mean_diff=float((b-a).mean()),n_cann_better=int((b<a).sum()),p=float(stats.ttest_rel(b,a).pvalue))
json.dump(summ,open('summary.json','w'),indent=1,default=float)
for part in ['freq','sev']:
    print('=== ',part)
    for k,v in summ[part].items():
        if k in('paired','cannraw_vs_ffnnraw'): print(k,v); continue
        print('%-12s dev %.5f sd %.5f  AE %.4f %s %s'%(k,v['test_dev'],v['sd'],v['test_ae'],
              ('aesd %.4f [%.3f,%.3f]'%(v['ae_sd'],v['ae_min'],v['ae_max'])) if 'ae_sd' in v else '',
              ('bestep %.1f [%d,%d] maxrun %d'%(v['best_ep_mean'],v['best_ep_min'],v['best_ep_max'],v['ep_run_max'])) if 'best_ep_mean' in v else ''))
