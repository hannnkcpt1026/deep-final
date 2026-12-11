# Shared helpers: variable lists, design matrices, deviance and A/E metrics, seed list.
import os, pandas as pd, numpy as np
# Seeds used for every neural network (override with env var SEEDS=1,2,3)
SEEDS=[int(x) for x in os.environ.get('SEEDS','1,2,3,4,5,6,7,8,9,10').split(',')]
NUMS=['VehPower','VehAge','DrivAge','BonusMalus','LogDensity']; CATS=['VehBrand','VehGas','Area','Region']
def load(part):
    if part=='freq':
        d=pd.read_csv('freq_binned.csv')
        d=d.merge(pd.read_csv('freq_pred_classical1.csv')[['IDpol','mu_glm_raw','mu_gam']],on='IDpol').merge(pd.read_csv('freq_pred_classical2.csv'),on='IDpol')
    else:
        d=pd.read_csv('sev_binned.csv')
        d=d.merge(pd.read_csv('sev_pred_classical1.csv')[['IDpol','mu_glm_raw','mu_gam']],on='IDpol').merge(pd.read_csv('sev_pred_classical2.csv'),on='IDpol')
    return d
def design(d,feat):
    tr=d.split=='train'; cols=[]
    if feat=='raw':
        for v in NUMS:
            m,s=d.loc[tr,v].mean(),d.loc[tr,v].std(); cols.append(((d[v]-m)/s).values[:,None])
    else:
        for v in NUMS: cols.append(pd.get_dummies(d[v+'_bin'].astype('category')).values.astype(float))
    for c in CATS: cols.append(pd.get_dummies(d[c].astype('category')).values.astype(float))
    return np.hstack(cols).astype(np.float32)
def pois_dev(N,mu):
    N=np.asarray(N,float); mu=np.asarray(mu,float)
    t=np.where(N>0,N*np.log(np.where(N>0,N,1)/mu),0.0)
    return float(2*np.mean(t-(N-mu)))
def gamma_dev(Y,mu,w):
    Y=np.asarray(Y,float); mu=np.asarray(mu,float); w=np.asarray(w,float)
    return float(2*np.mean(w*((Y-mu)/mu-np.log(Y/mu))))
def ae_freq(N,mu): return float(np.sum(N)/np.sum(mu))
def ae_sev(Y,mu,w): return float(np.sum(w*Y)/np.sum(w*mu))