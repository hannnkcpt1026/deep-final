# Step 1. Read freMTPL2freq.rda / freMTPL2sev.rda (CASdatasets 1.2-1) and save as CSV.
# Usage: python 01_load_data.py <path/to/CASdatasets/data>
# Outputs: freq_raw.csv, sev_raw.csv
import sys, pyreadr, pandas as pd
d=sys.argv[1]
f=pyreadr.read_r(d+'/freMTPL2freq.rda'); s=pyreadr.read_r(d+'/freMTPL2sev.rda')
for k,v in f.items(): print('freq',k,v.shape); print(v.dtypes); print(v.head(3))
for k,v in s.items(): print('sev',k,v.shape); print(v.dtypes); print(v.head(3))
fr=list(f.values())[0]; sv=list(s.values())[0]
fr.to_csv('freq_raw.csv',index=False); sv.to_csv('sev_raw.csv',index=False)
print('ClaimNb>4',(fr.ClaimNb>4).sum(),'Exposure>1',(fr.Exposure>1).sum(),'sumClaim',fr.ClaimNb.sum(),'clipped',fr.ClaimNb.clip(upper=4).sum())
print('pos',(fr.ClaimNb>0).mean(), 'sev rows',len(sv),'sev pols',sv.IDpol.nunique())
print('sev pols in freq', sv.IDpol.isin(fr.IDpol).sum())
print('Density<=0',(fr.Density<=0).sum(),'Exp<=0',(fr.Exposure<=0).sum(),'amt<=0',(sv.ClaimAmount<=0).sum())
