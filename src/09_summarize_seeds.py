# Step 4. Optimal depth-3 tree (<=8 contiguous bins) for each GAM term, weighted by policy counts,
# found exactly by dynamic programming under the evtree criterion n*log(MSE)+4*alpha*(m+1)*log(n), alpha=1.
# Inputs: gam_terms.csv  Outputs: bins.json
import pandas as pd, numpy as np, json
T=pd.read_csv('gam_terms.csv')
def seg_dp(x,w,f,K=8):
    o=np.argsort(x); x,w,f=x[o],w[o],f[o]; m=len(x)
    W=np.concatenate([[0],np.cumsum(w)]); S=np.concatenate([[0],np.cumsum(w*f)]); Q=np.concatenate([[0],np.cumsum(w*f*f)])
    def cost(i,j):  # segment [i,j) arrays allowed
        ww=W[j]-W[i]; ss=S[j]-S[i]; qq=Q[j]-Q[i]
        return qq-np.where(ww>0,ss*ss/np.maximum(ww,1e-300),0)
    INF=1e300; D=np.full((K+1,m+1),INF); B=np.zeros((K+1,m+1),int); D[0,0]=0
    for k in range(1,K+1):
        for j in range(k,m+1):
            i=np.arange(k-1,j); c=D[k-1,i]+cost(i,j); a=np.argmin(c); D[k,j]=c[a]; B[k,j]=i[a]
    n=W[-1]; best=None; res={}
    for k in range(1,min(K,m)+1):
        mse=D[k,m]/n; crit=n*np.log(max(mse,1e-300))+4*1*(k+1)*np.log(n)
        res[k]=crit
        if best is None or crit<res[best]: best=k
    # backtrack
    j=m; k=best; ends=[]
    while k>0: ends.append(j); j=B[k,j]; k-=1
    ends=sorted(ends); starts=[0]+ends[:-1]
    uppers=[float(x[e-1]) for e in ends]; lowers=[float(x[s]) for s in starts]
    means=[float((S[e]-S[s])/(W[e]-W[s])) for s,e in zip(starts,ends)]
    wts=[float(W[e]-W[s]) for s,e in zip(starts,ends)]
    tot=Q[m]-S[m]**2/W[m]
    return dict(k=best,lowers=lowers,uppers=uppers,means=means,weights=wts,r2=float(1-D[best,m]/tot))
out={}
for part in ['freq','sev']:
    out[part]={}
    for v in ['VehPower','VehAge','DrivAge','BonusMalus','LogDensity']:
        d=T[(T.part==part)&(T['var']==v)]
        out[part][v]=seg_dp(d.x.values.astype(float),d.w.values.astype(float),d.f.values.astype(float))
        r=out[part][v]; print(part,v,'k=',r['k'],'R2=%.4f'%r['r2'],'uppers',[round(u,2) for u in r['uppers']])
json.dump(out,open('bins.json','w'),indent=1)
