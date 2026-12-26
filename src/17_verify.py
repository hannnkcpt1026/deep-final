# Step 17. Independent checks: deviance vs scikit-learn, GLM refit in Python,
# NN means recomputed from saved predictions, numbers in slides/presentation.tex.
import json, re, numpy as np, pandas as pd
from sklearn.metrics import mean_poisson_deviance
from sklearn.linear_model import PoissonRegressor
from common import *
S=json.load(open('summary.json'))
d=load('freq'); t=(d.split=='test').values; tr=(d.split=='train').values
# 1 deviance function vs sklearn
print('poisson dev check', pois_dev(d.ClaimNb[t],d.mu_glm_raw[t]), mean_poisson_deviance(d.ClaimNb[t],d.mu_glm_raw[t]))
# 2 refit GLM-Raw in sklearn (rate model, weights=exposure)
X=pd.get_dummies(d[NUMS+CATS],columns=CATS,drop_first=True).astype(float)
for v in NUMS: m,sd=X.loc[tr,v].mean(),X.loc[tr,v].std(); X[v]=(X[v]-m)/sd
pr=PoissonRegressor(alpha=0,max_iter=3000,tol=1e-10).fit(X[tr],d.ClaimNb[tr]/d.Exposure[tr],sample_weight=d.Exposure[tr])
mu=pr.predict(X[t])*d.Exposure[t]
print('GLM-Raw test dev: R %.6f  sklearn %.6f'%(S['freq']['GLM-Raw']['test_dev'],mean_poisson_deviance(d.ClaimNb[t],mu)))
# 3 gamma deviance manual check on one model
s=load('sev'); ts=(s.split=='test').values
Y,w,m=s.Y[ts].values,s.Nsev[ts].values,s.mu_glm_raw[ts].values
print('gamma dev', gamma_dev(Y,m,w), 2*np.sum(w*((Y-m)/m-np.log(Y/m)))/len(Y))
# 4 NN means recomputed from saved predictions
for part,dd in [('freq',d),('sev',s)]:
    tt=(dd.split=='test').values
    for model in ['ffnn','cann']:
        for feat in ['raw','bin']:
            devs=[]
            for sd_ in SEEDS:
                mu=np.load(f'preds/{part}_{model}_{feat}_s{sd_}.npy').astype(float)
                devs.append(pois_dev(dd.ClaimNb[tt],mu) if part=='freq' else gamma_dev(dd.Y[tt],mu,dd.Nsev[tt]))
            name=f"{model.upper()}-{'Raw' if feat=='raw' else 'Binned'}"
            assert abs(np.mean(devs)-S[part][name]['test_dev'])<1e-6, (name, np.mean(devs), S[part][name]["test_dev"])
print('NN means reproduce from saved predictions: OK')
# 5 numbers typed on slides vs summary
import os
if len(SEEDS)!=10:
    print('slide-number check skipped (needs all 10 seeds)'); raise SystemExit
tex_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','slides','presentation.tex')
if not os.path.exists(tex_path):
    print('slide-number check skipped (slides/presentation.tex not in repo)'); raise SystemExit
tex=open(tex_path).read()
bad=[]
for part in ['freq','sev']:
    for name,v in S[part].items():
        if not isinstance(v,dict) or 'test_dev' not in v: continue
        val='%.5f'%v['test_dev']
        if val not in tex: bad.append((part,name,val))
        ae='%.4f'%v['test_ae']
        if name!='Homogeneous' and ae not in tex: bad.append((part,name,'AE',ae))
        if 'ae_min' in v:
            r='%.3f--%.3f'%(v['ae_min'],v['ae_max'])
            if r not in tex: bad.append((part,name,'range',r))
        if 'sd' in v and v.get('n'):
            sdv='(%.5f)'%v['sd']
            if sdv not in tex: bad.append((part,name,'sd',sdv))
print('missing/mismatched numbers:',bad)