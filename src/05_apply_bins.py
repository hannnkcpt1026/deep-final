# Step 5. Apply each part's cut points to all policies.
# Outputs: freq_binned.csv, sev_binned.csv
import pandas as pd, numpy as np, json
B=json.load(open('bins.json'))
nums=['VehPower','VehAge','DrivAge','BonusMalus','LogDensity']
for part,fn in [('freq','freq_clean.csv'),('sev','sev_clean.csv')]:
    d=pd.read_csv(fn)
    for v in nums:
        up=np.array(B[part][v]['uppers'][:-1])
        d[v+'_bin']=np.searchsorted(up, d[v].values, side='left')  # x<=up[0] ->0
    d.to_csv(fn.replace('_clean','_binned'),index=False)
    print(part, {v: d[v+'_bin'].nunique() for v in nums})
