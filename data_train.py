#%%
import torch 
import torch.nn as nn
import numpy as np
import pandas as pd

df =pd.read_csv('freMTPL2freq.csv')
print(df.shape)
print(df.head())
print(df.describe())
# %%
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
SEED = 2026
#資料處理
#df['IDpol'] = df['IDpol'].astype(int)#將保單 ID 轉成整數
#df['ClaimNb'] = df['ClaimNb'].clip(upper=4)#將超過 4 次的理賠次數改成 4 次
#df['Exposure'] = df['Exposure'].clip(upper=1.0)#將大於 1 年的 Exposure 改為 1
#df['LogDensity'] = np.log(df['Density'])#對人口密度取自然對數

# %%
df['IDpol'] = df['IDpol'].astype(int)

# 檢查資料
print("Exposure <= 0:", (df['Exposure'] <= 0).sum())
print("Exposure > 1:", (df['Exposure'] > 1).sum())
print("ClaimNb > 4:", (df['ClaimNb'] > 4).sum())
print("Density <= 0:", (df['Density'] <= 0).sum())

# 移除無法使用的資料
df = df[
    (df['Exposure'] > 0) &
    (df['Density'] > 0)
].copy()

# 沿用目前的資料清理設定
df['ClaimNb'] = df['ClaimNb'].clip(upper=4)
df['Exposure'] = df['Exposure'].clip(upper=1.0)

df['LogDensity'] = np.log(df['Density'])

#NUM = ['VehPower','VehAge','DrivAge','BonusMalus']
#CAT = ['VehBrand','VehGas','Area','Region']
NUM = [
    'VehPower',
    'VehAge',
    'DrivAge',
    'BonusMalus',
    'LogDensity'
]

CAT = [
    'VehBrand',
    'VehGas',
    'Area',
    'Region'
]

#切分
strat = (df['ClaimNb']>0).astype(int)#把保單分成兩類(「沒有發生理賠」與「至少發生一次理賠」)

#訓練集
idx_train , idx_tmp = train_test_split(df.index,test_size = 0.30,random_state = SEED,stratify = strat)

#驗證集 測試集
idx_val , idx_test = train_test_split(idx_tmp,test_size = 0.50,random_state = SEED,stratify = strat.loc[idx_tmp])

#先做一欄train 進行每一個人編碼(tr,va,te)
split = pd.Series('train',index = df.index)

#填回 val,test
split.loc[idx_val] = 'val'
split.loc[idx_test] = 'test'

#加入df
df['split'] = split
df[['IDpol','split']].to_csv('split.csv',index = False)
df.to_csv('data_processed_1.csv',index = False)
print(df['split'].value_counts())
print(df.head())

#按照split編組 計算出險比例
print(df.groupby('split')['ClaimNb'].apply(lambda s:(s>0).mean()))
tr,va,te = (df[df.split == s] for s in ['train','val','test'])


# %% GLM baseline
#做回歸
#先建立連續變數,轉換類別變數
pre = ColumnTransformer([
    ('num',StandardScaler(),NUM),
    ('cat',OneHotEncoder(drop = 'first',handle_unknown='ignore'),CAT)
])
Xtr = pre.fit_transform(tr)
Xva,Xte = pre.transform(va),pre.transform(te)

glm = PoissonRegressor(alpha = 0.0,max_iter=1000,solver='newton-cholesky')

#train 試作
y_tr = tr.ClaimNb/tr.Exposure
glm.fit(Xtr,y_tr,sample_weight = tr.Exposure)

def evaluate(name,X,d):
    lam = glm.predict(X)
    #期望次數
    mu = lam*d.Exposure 

    dev = mean_poisson_deviance(d.ClaimNb,mu)
    ae = d.ClaimNb.sum()/mu.sum()
    print(f'{name:5s}| Mean Poission Deviance = {dev:.5f} A/E = {ae:.4f}')
    return mu

#參考點 只有截距 null model
lam0 = tr.ClaimNb.sum()/tr.Exposure.sum()
print(f'Null val deviance ={mean_poisson_deviance(va.ClaimNb,lam0*va.Exposure):.5f}')

evaluate('train',Xtr,tr)
evaluate('val',Xva,va)
mu_te = evaluate('test',Xte,te)

df_1 = pd.DataFrame({'IDpol':te.IDpol,
                     'ClaimNb':te.ClaimNb,
                     'Exposure':te.Exposure,
                     'mu_hat':np.round(mu_te,4),
                     'model':'GLM_raw'}).to_csv('pred_test_GLM_raw.csv',index = False)


# %%
#FTNN CANN
#FFNN : log mu = log(e) + f_theta(x)
#CANN : log mu = log(e) + eta_GLM(x) + f_theta(x) （GLM 固定，NN 學修正項）
# Loss : Poisson NLL  ->  mean[ mu - N * log(mu) ]（省略常數）
import copy
import inspect
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device',device)

def dense(X):
    #dataframe 到float32 numpy
    if hasattr(X,'toarray'):
        X = X.toarray()
    return np.asarray(X,dtype=np.float32)

Xtr_np,Xva_np,Xte_np  = dense(Xtr),dense(Xva),dense(Xte)
print(Xtr.shape,Xva.shape,Xte.shape)

# eta_glm = log(lambda_GLM),Glm to log
#Poission GLM
def glm_eta(X):
    return (glm.intercept_ + X @ glm.coef_).astype(np.float32)

#檢查
def poisson_dev(y,mu):
    y,mu = np.asarray(y,float),np.asarray(mu,float)
    term = np.where(y>0,y*np.log(np.where(y>0,y,1)/mu),0.0)###
    return 2*np.mean(term - (y-mu))

mu_glm_va = np.exp(glm_eta(Xva_np))*va.Exposure.values
print('GLM val deviance',round(poisson_dev(va.ClaimNb,mu_glm_va),5))


# %%
# 神經網路
class Net(nn.Module):
    def __init__(self,d_in,hidden = (64,32)):
        super().__init__()
        layers,d =[],d_in
        for h in hidden:
            layers += [nn.Linear(d,h),nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d,1)

    def forward(self,x):
        return self.out(self.body(x)).squeeze(-1)

def T(a):
    return torch.tensor(np.asarray(a),dtype=torch.float32,device=device)

# 定義訓練程式
def run(model = 'ffnn',seed = 1,epochs = 200,batch = 10000,lr = 1e-3,patience = 15,
        hidden = (64,32)):
    # ffnn:log(mu) = log(e) + f(x)
    # cann:log(mu) = log(e) + glm_eta(x) + f(x)

    torch.manual_seed(seed);np.random.seed(seed)

    # 處理log(e)部分
    def offset(X,d):
        off = np.log(d.Exposure.values).astype(np.float32)
        return off if model=='ffnn' else off + glm_eta(X)

    Xt,ot,yt = T(Xtr_np),T(offset(Xtr_np,tr)),T(tr.ClaimNb.values)
    Xv,ov = T(Xva_np),T(offset(Xva_np,va))
    
    # 帶入net架構
    net = Net(Xtr_np.shape[1],hidden).to(device)
    with torch.no_grad():
        if model =='cann':
            nn.init.zeros_(net.out.weight);nn.init.zeros_(net.out.bias)
        else:
            net.out.bias.fill_(float(np.log(tr.ClaimNb.sum()/tr.Exposure.sum())))

    # 定義loss
    loss_fn = nn.PoissonNLLLoss(log_input=True,full=False)
    opt = torch.optim.Adam(net.parameters(),lr = lr)

    @torch.no_grad()
    def val_dev():
        net.eval()
        return poisson_dev(va.ClaimNb,torch.exp(ov + net(Xv)).cpu().numpy())

    best , best_state,wait,hist = val_dev(),copy.deepcopy(net.state_dict()),0,[]
    print(f'[{model} seed{seed}] epoch 0 val dev = {best:.5f}')
    
    n = len(Xt)
    # 進入epoch
    for ep in range(1,epochs + 1):
        net.train()
        perm = torch.randperm(n,device = device)
        # 針對訓練集做處理 進入batch 學參數theta
        for i in range(0,n,batch):
            b = perm[i:i+batch]
            loss = loss_fn(ot[b] + net(Xt[b]),yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

        dev = val_dev();hist.append(dev)
        
        # 判定到底真有比較好還是會early stop
        if dev < best - 1e-6:
            best,best_state,wait = dev,copy.deepcopy(net.state_dict()),0
        # 沒有比較好繼續
        else:
            wait +=1
        # 單純確認進度用
        if ep % 5 == 0:
            print(f'epoch{ep:3g}|val dev = {dev:.5f}|best{best:.5f}')
        if wait >= patience:
            print(f'early stop at epoch{ep}')
            break
    # 儲存起來
    net.load_state_dict(best_state)
    
    # 跑訓練好的驗證成果
    @torch.no_grad()
    def predict(X,d):
        net.eval()
        return torch.exp(T(offset(X,d)) + net(T(X))).cpu().numpy()

    res = {}
    for name,X,d in [('train',Xtr_np,tr),('val',Xva_np,va),('test',Xte_np,te)]:
        mu = predict(X,d)
        res[name] = (poisson_dev(d.ClaimNb,mu),d.ClaimNb.sum()/mu.sum())
        print(f'{name:5s}|deviance = {res[name][0]:.5f}| A/E = {res[name][1]:.4f}')
    return net,predict,res,hist

# %%
ffnn,ffnn_predict,ffnn_res,ffnn_hist = run('ffnn',seed = 1)
cann,cann_predict,cann_res,cann_hist = run('cann',seed = 1)

#%%
for tag,pred in [('FFNN_raw_seed1',ffnn_predict),('CANN_raw_seed1',cann_predict)]:
    pd.DataFrame({'IDpol':te.IDpol.values,
                  'ClaimNb':te.ClaimNb.values,
                  'Exposure':te.Exposure.values,
                  'mu_hat':pred(Xte_np,te),
                  'model':tag}).to_csv(f'pred_test_{tag}.csv',index = False)
# %%
import matplotlib.pyplot as plt

glm_val = poisson_dev(va.ClaimNb,mu_glm_va)

fig,ax = plt.subplots(figsize = (8,4.5))
for name,h in [('FFNN',ffnn_hist),('CANN',cann_hist)]:
    ep = range(1,len(h) + 1)
    line, = ax.plot(ep,h,label = name)
    best_ep = int(np.argmin(h)) + 1
    ax.scatter(best_ep,min(h),color = line.get_color(),zorder = 3)


ax.axhline(glm_val, ls="--", color="gray", label=f"GLM ({glm_val:.5f})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation mean Poisson deviance")
ax.set_title("Learning curves (Raw features, seed 1)")
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig("learning_curve_raw_seed1.png", dpi=200)
plt.show()
# %%彙整
def glm_res(X,d):
    mu = glm.predict(X)*d.Exposure.values
    return poisson_dev(d.ClaimNb,mu) ,d.ClaimNb.sum()/mu.sum()


glm_r = {name:glm_res(X,d) for name,X,d in [('train',Xtr,tr),('val',Xva,va),('test',Xte,te)]}

rows = []
for model,r in [('GLM-raw',glm_r),('FFNN-Raw',ffnn_res),('CANN-Raw',cann_res)]:
    rows.append({
            'model':model,
            'train_deviance':r['train'][0],
            'val_deviance':r['val'][0],
            'test_deviance': r['test'][0],
            'test_AE': r['test'][1]
    })

results = pd.DataFrame(rows)
results.to_csv('raw_model_comparison.csv',index = False)
print(results)
# %%
mu = glm.predict(Xtr) * tr.Exposure.values
print((mu == 0).sum(), mu.min(), mu.max())
print(np.abs(glm.coef_).max())
# %%驗證真實資料是非線性
# #分組drive age
# g = tr.groupby('DrivAge')[['ClaimNb','Exposure']].sum()
# #算頻率
# g['freq'] = g['ClaimNb']/g['Exposure']
# plt.plot(g.index,g['freq'],'o')
# plt.show()

def group_key(d,col):
    if col =="DrivAge" : return d[col].clip(18,90)
    if col =="BonusMalus": return d[col].clip(50,150)//5*5
    if col =="VehAge":return d[col].clip(0,20)
    if col =="VehPower":return d[col].clip(4,15)
    if col =="Density":return np.exp(np.log(d[col]).round(0))


cols = ["DrivAge", "BonusMalus", "VehAge", "VehPower", "Density"]

d = tr.copy()
d['mu_glm'] = np.exp(glm_eta(Xtr_np))*d['Exposure']

fig,axes = plt.subplots(2,3,figsize=(14,8))

for ax,col in zip(axes.flat,cols):
    g = d.groupby(group_key(d,col))[['ClaimNb','Exposure','mu_glm']].sum()
    g = g[g['Exposure']>=200]
    
    g['freq_obs'] = g['ClaimNb']/g['Exposure']
    g['freq_glm'] = g['mu_glm']/g['Exposure']
    ax.plot(g.index,g['freq_obs'],'o',label = 'Observed')
    ax.plot(g.index,g['freq_glm'],'-',label = 'Raw GLM')
    ax.set_ylabel('ClaimNb frequency')
    if col =='Density':
        ax.set_xscale('log')
    ax.set_title(col)
axes.flat[0].legend()    
axes.flat[-1].axis('off')
plt.tight_layout()
plt.savefig('oneway_observed_vs_glm.png', dpi=200)
plt.show()
# %%
