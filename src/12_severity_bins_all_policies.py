# Step 7. Train FFNN or CANN (Raw or Binned) for frequency or severity, one run per seed.
# MLP 64-32 ReLU, Adam 1e-3, batch 10,000, max 200 epochs, early stopping (patience 15) on validation deviance.
# Usage: python 07_train_nn.py <freq|sev> <ffnn|cann> <raw|bin> <seeds e.g. 1,2,3>
# Outputs: appends to runs.jsonl; test predictions in preds/
import sys, json, time, numpy as np, jax, jax.numpy as jnp, optax
from common import *
jax.config.update('jax_platforms','cpu')
part,model,feat=sys.argv[1],sys.argv[2],sys.argv[3]; seeds=[int(s) for s in sys.argv[4].split(',')]
d=load(part); X=design(d,feat)
sp={s:(d.split==s).values for s in ['train','valid','test']}
if part=='freq':
    y=d.ClaimNb.values.astype(np.float32); w=np.ones(len(d),np.float32)
    base=np.log(d.Exposure.values) if model=='ffnn' else np.log(d['mu_glm_raw' if feat=='raw' else 'mu_glm_bin'].values)
else:
    y=d.Y.values.astype(np.float32); w=d.Nsev.values.astype(np.float32)
    base=np.zeros(len(d)) if model=='ffnn' else np.log(d['mu_glm_raw' if feat=='raw' else 'mu_glm_bin'].values)
base=base.astype(np.float32)
tr=sp['train']
if model=='ffnn':
    b0=float(np.log(y[tr].sum()/np.exp(base[tr]).sum())) if part=='freq' else float(np.log((w[tr]*y[tr]).sum()/w[tr].sum()))
def init(key,din):
    k1,k2,k3=jax.random.split(key,3)
    def he(k,a,b): lim=np.sqrt(6/a); return jax.random.uniform(k,(a,b),minval=-lim,maxval=lim)
    p={'W1':he(k1,din,64),'b1':jnp.zeros(64),'W2':he(k2,64,32),'b2':jnp.zeros(32)}
    if model=='cann': p.update(W3=jnp.zeros((32,1)),b3=jnp.zeros(1))
    else:
        lim=np.sqrt(6/(32+1)); p.update(W3=jax.random.uniform(k3,(32,1),minval=-lim,maxval=lim),b3=jnp.array([b0]))
    return p
def eta(p,x,o):
    h=jax.nn.relu(x@p['W1']+p['b1']); h=jax.nn.relu(h@p['W2']+p['b2']); return (h@p['W3']+p['b3'])[:,0]+o
if part=='freq':
    def nll(p,x,o,yy,ww): e=eta(p,x,o); return jnp.mean(jnp.exp(e)-yy*e)
else:
    def nll(p,x,o,yy,ww): e=eta(p,x,o); return jnp.mean(ww*(yy*jnp.exp(-e)+e))
opt=optax.adam(1e-3)
@jax.jit
def step(p,s,x,o,yy,ww):
    l,g=jax.value_and_grad(nll)(p,x,o,yy,ww); u,s=opt.update(g,s,p); return optax.apply_updates(p,u),s,l
@jax.jit
def predict(p,x,o): return jnp.exp(eta(p,x,o))
def dev(mu,mask):
    return pois_dev(y[mask],mu) if part=='freq' else gamma_dev(y[mask],mu,w[mask])
def ae(mu,mask):
    return ae_freq(y[mask],mu) if part=='freq' else ae_sev(y[mask],mu,w[mask])
Xtr,otr,ytr,wtr=X[tr],base[tr],y[tr],w[tr]; ntr=len(ytr)
Xv,ov=jnp.asarray(X[sp['valid']]),jnp.asarray(base[sp['valid']]); Xt,ot=jnp.asarray(X[sp['test']]),jnp.asarray(base[sp['test']])
BS=10000; MAXE=200; PAT=15
for seed in seeds:
    t0=time.time(); key=jax.random.PRNGKey(seed); rng=np.random.default_rng(seed)
    p=init(key,X.shape[1]); s=opt.init(p)
    mu0=np.asarray(predict(p,Xv,ov)); best=dev(mu0,sp['valid']); bestp=p; beste=0; curve=[best]; wait=0
    for ep in range(1,MAXE+1):
        perm=rng.permutation(ntr)
        for i in range(0,ntr,BS):
            b=perm[i:i+BS]; p,s,_=step(p,s,Xtr[b],otr[b],ytr[b],wtr[b])
        v=dev(np.asarray(predict(p,Xv,ov)),sp['valid']); curve.append(v)
        if v<best-1e-9: best,bestp,beste,wait=v,p,ep,0
        else:
            wait+=1
            if wait>=PAT: break
    mut=np.asarray(predict(bestp,Xt,ot))
    res=dict(part=part,model=model,feat=feat,seed=seed,best_epoch=beste,epochs_run=ep,val_dev=best,
             test_dev=dev(mut,sp['test']),test_ae=ae(mut,sp['test']),val_ae=ae(np.asarray(predict(bestp,Xv,ov)),sp['valid']),
             curve=curve,secs=time.time()-t0,n_inputs=int(X.shape[1]))
    np.save(f'preds/{part}_{model}_{feat}_s{seed}.npy',mut.astype(np.float32))
    with open('runs.jsonl','a') as f: f.write(json.dumps(res)+'\n')
    print(part,model,feat,seed,'best_ep',beste,'ran',ep,'val %.5f test %.5f AE %.4f'%(best,res['test_dev'],res['test_ae']),'%.0fs'%res['secs'],flush=True)
