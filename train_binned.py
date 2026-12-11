# %%
"""方案 B+：GLM-Binned、FFNN-Binned、CANN-Binned 比較。

在 data_binned.csv 所在的專案資料夾執行：python train_binned.py
使用 Python 重新擬合 GLM-Binned 作為 CANN 固定基底；
若要與 R 建立的 GLM 完全一致，需改成載入 R 匯出的逐筆基底預測。
"""
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.preprocessing import OneHotEncoder

SEED_SPLIT = 2026
SEED_NN = 1
EPOCHS = 200
BATCH_SIZE = 10000
LEARNING_RATE = 1e-3
PATIENCE = 15
HIDDEN = (64, 32)
DATA_FILE = Path("data_binned.csv")
OUTPUT_DIR = Path("binned_results")
OUTPUT_DIR.mkdir(exist_ok=True)

BIN = ["VehPower_bin", "VehAge_bin", "DrivAge_bin", "BonusMalus_bin", "LogDensity_bin"]
CAT = ["VehBrand", "VehGas", "Area", "Region"]
FEATURES = BIN + CAT

# %% 1. 載入 Python / R 共用的分箱資料，絕對不重新抽樣切分
df = pd.read_csv(DATA_FILE)
required = ["IDpol", "ClaimNb", "Exposure", "split"] + FEATURES
missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f"缺少欄位：{sorted(missing)}")
if df[required].isna().any().any():
    raise ValueError("必要欄位存在缺失值，請先檢查 data_binned.csv")
if not (df["Exposure"] > 0).all():
    raise ValueError("Exposure 必須全部大於 0")
if not (df["ClaimNb"] >= 0).all():
    raise ValueError("ClaimNb 不可為負")
if df["IDpol"].duplicated().any():
    raise ValueError("IDpol 有重複值；請先確認保單識別規則")
if set(df["split"].unique()) != {"train", "val", "test"}:
    raise ValueError("split 必須只包含 train、val、test 且三組均存在")

# 葉節點編號是「類別」，不是連續變數
for c in BIN:
    df[c] = df[c].astype("string")
for c in CAT:
    df[c] = df[c].astype("string")

tr = df[df["split"] == "train"].copy()
va = df[df["split"] == "val"].copy()
te = df[df["split"] == "test"].copy()
print("資料筆數：", {"train": len(tr), "val": len(va), "test": len(te)})

# %% 2. One-hot 編碼（只在 train fit）
encoder = ColumnTransformer([
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), FEATURES)
])
Xtr = encoder.fit_transform(tr).astype(np.float32)
Xva = encoder.transform(va).astype(np.float32)
Xte = encoder.transform(te).astype(np.float32)
print("輸入維度：", Xtr.shape, Xva.shape, Xte.shape)

# %% 3. GLM-Binned：預測每單位 Exposure 的理賠頻率 lambda
glm = PoissonRegressor(alpha=0.0, max_iter=1000, solver="newton-cholesky")
glm.fit(Xtr, tr["ClaimNb"].to_numpy() / tr["Exposure"].to_numpy(),
        sample_weight=tr["Exposure"].to_numpy())

def metrics(y, mu):
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    if not np.isfinite(mu).all() or (mu <= 0).any():
        raise ValueError("預測 mu 必須為正且有限")
    return (float(mean_poisson_deviance(y, mu)), float(y.sum() / mu.sum()))

# 由「這次 Python 重建的 GLM」取得三組基底預測，CANN 將完全沿用同一個基底
base_lambda = {name: glm.predict(X).astype(np.float32)
               for name, X in (("train", Xtr), ("val", Xva), ("test", Xte))}

def base_mu(name, d):
    return base_lambda[name].astype(np.float64) * d["Exposure"].to_numpy()

results = []
for name, d in (("train", tr), ("val", va), ("test", te)):
    dev, ae = metrics(d["ClaimNb"], base_mu(name, d))
    print(f"GLM-Binned {name:5s} | Deviance={dev:.5f} | A/E={ae:.4f}")
    results.append({"model": "GLM-Binned", "split": name, "seed": None,
                    "deviance": dev, "AE": ae})

# %% 4. 神經網路：和 Raw 版本完全相同的兩層 MLP
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("訓練裝置：", device)

class Net(nn.Module):
    def __init__(self, d_in, hidden=(64, 32)):
        super().__init__()
        layers = []
        d = d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        return self.out(self.body(x)).squeeze(-1)

def tensor(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32),
                           dtype=torch.float32, device=device)

xs = {"train": tensor(Xtr), "val": tensor(Xva), "test": tensor(Xte)}
datasets = {"train": tr, "val": va, "test": te}
y_train = tensor(tr["ClaimNb"].to_numpy())

# FFNN：log(mu) = log(exposure) + NN(x)
# CANN：log(mu) = log(exposure) + log(lambda_GLM_binned) + NN(x)
def make_offset(name, model):
    d = datasets[name]
    result = np.log(d["Exposure"].to_numpy(dtype=np.float64))
    if model == "CANN-Binned":
        result = result + np.log(base_lambda[name].astype(np.float64))
    return tensor(result)

def run(model_name, seed=1):
    if model_name not in ("FFNN-Binned", "CANN-Binned"):
        raise ValueError(model_name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    offsets = {name: make_offset(name, model_name) for name in datasets}

    net = Net(Xtr.shape[1], HIDDEN).to(device)
    with torch.no_grad():
        if model_name == "CANN-Binned":
            nn.init.zeros_(net.out.weight)
            nn.init.zeros_(net.out.bias)
        else:
            rate = tr["ClaimNb"].sum() / tr["Exposure"].sum()
            net.out.bias.fill_(float(np.log(rate)))

    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.PoissonNLLLoss(log_input=True, full=False)

    @torch.no_grad()
    def predict_mu(name):
        net.eval()
        return torch.exp(offsets[name] + net(xs[name])).cpu().numpy().astype(np.float64)

    best_dev = metrics(va["ClaimNb"], predict_mu("val"))[0]
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = 0
    wait = 0
    history = [{"epoch": 0, "val_deviance": best_dev}]
    print(f"[{model_name} seed {seed}] epoch 0 | val={best_dev:.5f}")

    n = len(tr)
    for epoch in range(1, EPOCHS + 1):
        net.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, BATCH_SIZE):
            ix = perm[start:start + BATCH_SIZE]
            log_mu = offsets["train"][ix] + net(xs["train"][ix])
            loss = loss_fn(log_mu, y_train[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        dev = metrics(va["ClaimNb"], predict_mu("val"))[0]
        history.append({"epoch": epoch, "val_deviance": dev})
        if dev < best_dev - 1e-6:
            best_dev = dev
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
        if epoch % 5 == 0:
            print(f"[{model_name}] epoch {epoch:3d} | val={dev:.5f} | best={best_dev:.5f}")
        if wait >= PATIENCE:
            print(f"[{model_name}] Early stopping：epoch={epoch}，最佳 epoch={best_epoch}")
            break

    net.load_state_dict(best_state)
    torch.save(net.state_dict(), OUTPUT_DIR / f"{model_name}_seed{seed}.pt")
    pd.DataFrame(history).to_csv(OUTPUT_DIR / f"history_{model_name}_seed{seed}.csv", index=False)
    for name, d in datasets.items():
        dev, ae = metrics(d["ClaimNb"], predict_mu(name))
        print(f"{model_name:12s} {name:5s} | Deviance={dev:.5f} | A/E={ae:.4f}")
        results.append({"model": model_name, "split": name, "seed": seed,
                        "deviance": dev, "AE": ae})
    return net, history, predict_mu

# %% 5. 訓練兩個 NN
ffnn, ffnn_hist, ffnn_pred = run("FFNN-Binned", SEED_NN)
cann, cann_hist, cann_pred = run("CANN-Binned", SEED_NN)

# %% 6. 儲存三模型 test 預測，欄位與 Raw 實驗一致
def save_pred(model_name, d, mu, filename):
    out = pd.DataFrame({
        "IDpol": d["IDpol"].to_numpy(),
        "ClaimNb": d["ClaimNb"].to_numpy(),
        "Exposure": d["Exposure"].to_numpy(),
        "mu_hat": mu,
        "lambda_hat": mu / d["Exposure"].to_numpy(),
        "model": model_name
    })
    out.to_csv(OUTPUT_DIR / filename, index=False)

save_pred("GLM-Binned-Python", te, base_mu("test", te), "pred_test_GLM_binned_python.csv")
save_pred("FFNN-Binned", te, ffnn_pred("test"), "pred_test_FFNN_binned_seed1.csv")
save_pred("CANN-Binned", te, cann_pred("test"), "pred_test_CANN_binned_seed1.csv")

# %% 7. 儲存比較表和 learning curve
result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_DIR / "binned_model_comparison.csv", index=False)
print("\n各模型比較：")
print(result_df.pivot(index="model", columns="split", values="deviance").round(6))
print("\n測試集 A/E：")
print(result_df[result_df["split"] == "test"][["model", "AE"]].to_string(index=False))

plt.figure(figsize=(8, 4.5))
for label, hist in (("FFNN-Binned", ffnn_hist), ("CANN-Binned", cann_hist)):
    h = pd.DataFrame(hist)
    plt.plot(h["epoch"], h["val_deviance"], label=label)

glm_val = metrics(va["ClaimNb"], base_mu("val", va))[0]
plt.axhline(glm_val, linestyle="--", color="gray", label=f"GLM-Binned ({glm_val:.5f})")
plt.xlabel("Epoch")
plt.ylabel("Validation Mean Poisson Deviance")
plt.title("Learning Curves (Binned Features, Seed 1)")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "learning_curve_binned_seed1.png", dpi=200)
plt.close()
print("\n完成：輸出已儲存在 binned_results/ 資料夾")
