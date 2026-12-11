# Step 10. Diebold-Mariano tests on per-policy test deviance (NN losses averaged over seeds).
# Outputs: dm.json
import json, numpy as np, glob
from scipy import stats
from common import *
out={}
def obs_loss(part,d,mu):
    t=(d.split=='test').values
    if part=='freq':
        N=d.ClaimNb[t].values.astype(float); return 2*(np.where(N>0,N*np.log(np.where(N>0,N,1)/mu),0)-(N-mu))
    Y=d.Y[t].values; w=d.Nsev[t].values; return 2*w*((Y-mu)/mu-np.log(Y/mu))
for part in ['freq','sev']:
    d=load(part); t=(d.split=='test').values; L={}
    for m,c in [('GLM-Raw','mu_glm_raw'),('GAM','mu_gam'),('GLM-Binned','mu_glm_bin')]: L[m]=obs_loss(part,d,d.loc[t,c].values)
    trn=(d.split=='train').values
    if part=='freq': L['Homogeneous']=obs_loss(part,d,(d.ClaimNb[trn].sum()/d.Exposure[trn].sum())*d.Exposure[t].values)
    else: L['Homogeneous']=obs_loss(part,d,np.full(t.sum(),(d.Nsev[trn]*d.Y[trn]).sum()/d.Nsev[trn].sum()))
    for model in ['ffnn','cann']:
        for feat in ['raw','bin']:
            ls=[obs_loss(part,d,np.load(f'preds/{part}_{model}_{feat}_s{s}.npy').astype(float)) for s in SEEDS]
            L[f"{model.upper()}-{'Raw' if feat=='raw' else 'Binned'}"]=np.mean(ls,axis=0)
    pairs=[('GLM-Binned','GLM-Raw'),('FFNN-Binned','FFNN-Raw'),('CANN-Binned','CANN-Raw'),('GLM-Binned','GAM'),('CANN-Raw','FFNN-Raw'),('CANN-Binned','GLM-Binned'),('GLM-Raw','Homogeneous'),('GAM','Homogeneous'),('CANN-Binned','FFNN-Binned')]
    out[part]={}
    for a,b in pairs:
        dlt=L[a]-L[b]; n=len(dlt); tstat=dlt.mean()/(dlt.std(ddof=1)/np.sqrt(n)); p=2*stats.norm.sf(abs(tstat))
        out[part][f'{a} vs {b}']=dict(mean_diff=float(dlt.mean()),t=float(tstat),p_two_sided=float(p))
        print(part,'%-26s diff %+.6f  t %+.2f  p %.4f'%(f'{a}-{b}',dlt.mean(),tstat,p))
json.dump(out,open('dm.json','w'),indent=1)
