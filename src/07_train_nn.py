# Step 2. Clean (ClaimNb<=4, Exposure<=1, log Density), stratified 70/15/15 policy split,
# severity table with training 99.5% cap and loading factor.
# Outputs: freq_clean.csv, sev_clean.csv, prep_stats.json
import pandas as pd, numpy as np, json
from sklearn.model_selection import train_test_split
fr=pd.read_csv('freq_raw.csv'); sv=pd.read_csv('sev_raw.csv')
fr['IDpol']=fr['IDpol'].astype(int); sv['IDpol']=sv['IDpol'].astype(int)
fr['ClaimNb']=fr['ClaimNb'].clip(upper=4).astype(int)
fr['Exposure']=fr['Exposure'].clip(upper=1.0)
fr['LogDensity']=np.log(fr['Density'])
for c in ['VehPower','VehAge','DrivAge','BonusMalus']: fr[c]=fr[c].astype(int)
y=(fr.ClaimNb>0).astype(int)
idx=np.arange(len(fr))
tr,tmp=train_test_split(idx,test_size=0.30,stratify=y,random_state=2026)
va,te=train_test_split(tmp,test_size=0.50,stratify=y.iloc[tmp],random_state=2026)
split=np.empty(len(fr),dtype=object); split[tr]='train'; split[va]='valid'; split[te]='test'
fr['split']=split
stats={s:{'policies':int((fr.split==s).sum()),'claims':int(fr.ClaimNb[fr.split==s].sum()),'pos_rate':float((fr.ClaimNb[fr.split==s]>0).mean())} for s in ['train','valid','test']}
# severity
sv=sv.merge(fr[['IDpol','split']],on='IDpol',how='left')
assert sv.split.notna().all()
cap=float(np.quantile(sv.loc[sv.split=='train','ClaimAmount'],0.995))
sv['AmtCap']=sv.ClaimAmount.clip(upper=cap)
ntr=sv.split=='train'
loading=float(sv.loc[ntr,'ClaimAmount'].sum()/sv.loc[ntr,'AmtCap'].sum())
ncapped_all=int((sv.ClaimAmount>cap).sum()); ncapped_tr=int((sv.ClaimAmount[ntr]>cap).sum())
pol=sv.groupby('IDpol').agg(Nsev=('AmtCap','size'),Y=('AmtCap','mean')).reset_index()
feat=fr.drop(columns=['ClaimNb','Exposure'])
pol=pol.merge(feat,on='IDpol',how='left')
sstats={s:{'policies':int((pol.split==s).sum()),'claims':int(pol.Nsev[pol.split==s].sum())} for s in ['train','valid','test']}
fr.to_csv('freq_clean.csv',index=False); pol.to_csv('sev_clean.csv',index=False)
out=dict(n=len(fr),freq_split=stats,cap=cap,loading=loading,ncapped_all=ncapped_all,ncapped_train=ncapped_tr,sev_split=sstats,
 sev_policies=int(len(pol)),sev_claims=int(pol.Nsev.sum()),pos_rate=float(y.mean()))
json.dump(out,open('prep_stats.json','w'),indent=1); print(json.dumps(out,indent=1))
