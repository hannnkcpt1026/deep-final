# Step 15. Pure premium = frequency x severity x loading on all test policies;
# balance ratio and Gini index with 500 bootstrap resamples.
# Outputs: premium.json
import json, numpy as np, pandas as pd
from common import SEEDS
P0=json.load(open('prep_stats.json')); LOAD=P0['loading']
fr=pd.read_csv('freq_clean.csv'); sv=pd.read_csv('sev_raw.csv'); sv['IDpol']=sv.IDpol.astype(int)
te=fr[fr.split=='test'][['IDpol','Exposure','ClaimNb']].reset_index(drop=True)
loss=sv.groupby('IDpol').ClaimAmount.sum(); te['L']=te.IDpol.map(loss).fillna(0.0).values
# frequency predictions (test, same row order as freq_binned test rows)
fb=pd.read_csv('freq_binned.csv')[['IDpol','split']]; ftest_ids=fb[fb.split=='test'].IDpol.values
assert (ftest_ids==te.IDpol.values).all()
c1=pd.read_csv('freq_pred_classical1.csv'); c2=pd.read_csv('freq_pred_classical2.csv')
fc=c1.merge(c2,on='IDpol').set_index('IDpol').loc[te.IDpol]
sa=pd.read_csv('sev_pred_allpolicies.csv').set_index('IDpol').loc[te.IDpol]
sids=np.load('preds_all/sev_testIDs.npy'); assert (sids==te.IDpol.values).all()
# training severity mean (capped) for constant-severity reference
sc=pd.read_csv('sev_clean.csv'); trs=sc[sc.split=='train']; sev_const=float((trs.Nsev*trs.Y).sum()/trs.Nsev.sum())
L=te.L.values; n=len(L)
def gini_sorted(order,L,w=None):
    if w is None: w=np.ones_like(L)
    wo=w[order]; lo=(L*w)[order]
    x=np.cumsum(wo)/wo.sum(); y=np.cumsum(lo)/lo.sum()
    xp=np.concatenate([[0],x]); yp=np.concatenate([[0],y])
    auc=np.sum((xp[1:]-xp[:-1])*(yp[1:]+yp[:-1])/2)
    return 1-2*auc
tariffs={}
cls={'GLM-Raw':('mu_glm_raw','sev_glm_raw'),'GAM':('mu_gam','sev_gam'),'GLM-Binned':('mu_glm_bin','sev_glm_bin')}
for k,(f,s_) in cls.items(): tariffs[k]=[fc[f].values*sa[s_].values*LOAD]
for model in ['ffnn','cann']:
    for feat in ['raw','bin']:
        k=f"{model.upper()}-{'Raw' if feat=='raw' else 'Binned'}"
        tariffs[k]=[np.load(f'preds/freq_{model}_{feat}_s{s}.npy').astype(float)*np.load(f'preds_all/sev_{model}_{feat}_s{s}.npy').astype(float)*LOAD for s in SEEDS]
freqonly={'GLM-Raw':[fc.mu_glm_raw.values],'GAM':[fc.mu_gam.values],'GLM-Binned':[fc.mu_glm_bin.values]}
for model in ['ffnn','cann']:
    for feat in ['raw','bin']:
        k=f"{model.upper()}-{'Raw' if feat=='raw' else 'Binned'}"
        freqonly[k]=[np.load(f'preds/freq_{model}_{feat}_s{s}.npy').astype(float) for s in SEEDS]
orders={k:[np.argsort(p,kind='stable') for p in v] for k,v in tariffs.items()}
forders={k:[np.argsort(p,kind='stable') for p in v] for k,v in freqonly.items()}
res={}
for k,v in tariffs.items():
    g=[gini_sorted(o,L) for o in orders[k]]; gf=[gini_sorted(o,L) for o in forders[k]]
    bal=[p.sum()/L.sum() for p in v]
    res[k]=dict(gini=float(np.mean(g)),gini_sd=float(np.std(g,ddof=1)) if len(g)>1 else 0.0,gini_freqonly=float(np.mean(gf)),
                balance=float(np.mean(bal)),bal_min=float(min(bal)),bal_max=float(max(bal)),pred_total=float(np.mean([p.sum() for p in v])))
# bootstrap paired differences and CIs
rng=np.random.default_rng(2026); Bn=500
boot={k:[] for k in tariffs}; bootf={k:[] for k in tariffs}
for b in range(Bn):
    w=rng.multinomial(n,np.full(n,1/n)).astype(float)
    for k in tariffs:
        boot[k].append(np.mean([gini_sorted(o,L,w) for o in orders[k]]))
for k in tariffs: res[k]['gini_ci']=[float(np.percentile(boot[k],2.5)),float(np.percentile(boot[k],97.5))]
diffs={}
for a,b in [('GLM-Binned','GLM-Raw'),('FFNN-Binned','FFNN-Raw'),('CANN-Binned','CANN-Raw'),('CANN-Binned','GLM-Binned'),('GLM-Binned','GAM')]:
    d=np.array(boot[a])-np.array(boot[b]); diffs[f'{a} - {b}']=dict(point=res[a]['gini']-res[b]['gini'],ci=[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))],share_pos=float((d>0).mean()))
out=dict(loading=LOAD,observed_total=float(L.sum()),n=n,n_claims_pol=int((L>0).sum()),max_loss=float(L.max()),top10_share=float(np.sort(L)[-10:].sum()/L.sum()),
         sev_const=sev_const,res=res,diffs=diffs)
json.dump(out,open('premium.json','w'),indent=1)
print('observed total %.0f, top-10 policies share %.1f%%, max %.0f'%(L.sum(),100*out['top10_share'],L.max()))
for k,v in res.items(): print('%-12s Gini %.4f (sd %.4f) CI[%.4f,%.4f] freq-only %.4f  balance %.3f [%.3f,%.3f]'%(k,v['gini'],v['gini_sd'],*v['gini_ci'],v['gini_freqonly'],v['balance'],v['bal_min'],v['bal_max']))
for k,v in diffs.items(): print(k,'%+.4f CI[%+.4f,%+.4f] P(>0)=%.2f'%(v['point'],*v['ci'],v['share_pos']))