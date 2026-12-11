# Step 8. Test deviance and A/E for GLM-Raw, GAM, GLM-Binned and the intercept-only model.
# Outputs: classical_metrics.json
import json, numpy as np
from common import *
out={}
for part in ['freq','sev']:
    d=load(part); t=(d.split=='test').values; trn=(d.split=='train').values
    out[part]={}
    for m,c in [('GLM-Raw','mu_glm_raw'),('GAM','mu_gam'),('GLM-Binned','mu_glm_bin')]:
        mu=d.loc[t,c].values
        if part=='freq':
            out[part][m]=dict(test_dev=pois_dev(d.ClaimNb[t],mu),test_ae=ae_freq(d.ClaimNb[t],mu),train_ae=ae_freq(d.ClaimNb[trn],d.loc[trn,c]))
        else:
            out[part][m]=dict(test_dev=gamma_dev(d.Y[t],mu,d.Nsev[t]),test_ae=ae_sev(d.Y[t],mu,d.Nsev[t]),train_ae=ae_sev(d.Y[trn],d.loc[trn,c],d.Nsev[trn]))
    # homogeneous model reference
    if part=='freq':
        lam=d.ClaimNb[trn].sum()/d.Exposure[trn].sum(); mu=lam*d.Exposure[t]
        out[part]['Homogeneous']=dict(test_dev=pois_dev(d.ClaimNb[t],mu),test_ae=ae_freq(d.ClaimNb[t],mu))
    else:
        m0=(d.Nsev[trn]*d.Y[trn]).sum()/d.Nsev[trn].sum(); mu=np.full(t.sum(),m0)
        out[part]['Homogeneous']=dict(test_dev=gamma_dev(d.Y[t],mu,d.Nsev[t]),test_ae=ae_sev(d.Y[t],mu,d.Nsev[t]))
json.dump(out,open('classical_metrics.json','w'),indent=1); print(json.dumps(out,indent=1))
