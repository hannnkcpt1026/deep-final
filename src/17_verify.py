# Step 12. Apply severity cut points to every policy (needed for pure premium).
# Outputs: freq_sevbins.csv
import pandas as pd, numpy as np, json
B=json.load(open('bins.json')); NUMS=['VehPower','VehAge','DrivAge','BonusMalus','LogDensity']
d=pd.read_csv('freq_clean.csv')
for v in NUMS: d[v+'_bin']=np.searchsorted(np.array(B['sev'][v]['uppers'][:-1]), d[v].values, side='left')
d.to_csv('freq_sevbins.csv',index=False); print(d.shape)
