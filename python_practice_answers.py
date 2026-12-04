# %% [markdown]
# # Python 語法練習 — 解答
# 「猜輸出」題的答案寫在註解；「動手寫」題給一種寫法，你的寫法不同但通過 assert 也對。

# %% 0. 準備
import numpy as np
import pandas as pd

policies = [
    {"id": 1, "claims": 0, "exposure": 1.00, "age": 45},
    {"id": 2, "claims": 1, "exposure": 0.50, "age": 23},
    {"id": 3, "claims": 0, "exposure": 0.25, "age": 67},
    {"id": 4, "claims": 2, "exposure": 1.00, "age": 31},
]

# %% 1-1
# A 在迴圈裡面：印 4 次，依序 0, 1, 1, 3（最後一次是 3）
# B 在迴圈外面：只印 1 次，值是 3
# → 這就是你 Net 裡 self.body 縮排錯的狀況：放在迴圈裡會「每一圈都做一次」

# %% 1-2
claimed_exposure = 0
for p in policies:
    if p["claims"] > 0:
        claimed_exposure += p["exposure"]
assert claimed_exposure == 1.5
print("1-2 通過")

# %% 2-1
# 印出 2 3
# 右邊先整個算完 (b, a+b) = (2, 3)，再一次指派給 a, b
# 所以不是「先改 a 再用新的 a 算 b」

# %% 2-2
def summarize(ps):
    n = sum(p["claims"] for p in ps)
    e = sum(p["exposure"] for p in ps)
    return n, e, n / e          # 回傳的其實是一個 tuple

n_claims, total_exp, freq = summarize(policies)
assert (n_claims, total_exp) == (3, 2.75)
print("2-2 通過", round(freq, 4))

# %% 3-1
# x = [1, 2, 3, 4]（長度 4）：+= 把另一個 list 的「元素」接上去
# y = [1, 2, [3, 4]]（長度 3）：append 把整個 list 當成「一個元素」放進去

# %% 3-2
# 印出 a=10, b=20, c=30
# show(args) 會報錯：只傳了 1 個參數（整個 list），但函式要 3 個
# nn.Sequential(*layers) 同理：把 list 裡的每一層拆開，當成多個參數傳入

# %% 3-3
d_in, hidden = 40, (64, 32)
layers, d = [], d_in
for h in hidden:
    layers += [f"Linear({d}->{h})", "ReLU"]
    d = h
assert layers == ["Linear(40->64)", "ReLU", "Linear(64->32)", "ReLU"]
assert d == 32
print("3-3 通過")

# %% 4-1
# ffnn | seed=1 | lr=0.001
# cann | seed=1 | lr=0.001
# ffnn | seed=5 | lr=0.001
# cann | seed=1 | lr=0.01
# 位置參數照順序對應；用名字指定（seed=5）可以跳過前面的參數

# %% 4-2
def cap(x, upper=4):
    return min(x, upper)
assert cap(16) == 4 and cap(2) == 2 and cap(1.7, upper=1) == 1
print("4-2 通過")

# %% 5-1
labels = []
for p in policies:
    label = "claim" if p["claims"] > 0 else "no claim"
    labels.append(label)
assert labels == ["no claim", "claim", "no claim", "claim"]
print("5-1 通過")
# 進階：一行 list comprehension
# labels = ["claim" if p["claims"] > 0 else "no claim" for p in policies]

# %% 5-2
def offset(log_e, eta, model):
    return log_e + eta if model == "cann" else log_e
assert offset(-0.5, 0.2, "cann") == -0.3 and offset(-0.5, 0.2, "ffnn") == -0.5
print("5-2 通過")

# %% 6-1
# epoch   7 | val dev = 0.30744     ← :3d 整數佔 3 格、靠右
# train |0.320                     ← :6s 字串佔 6 格、靠左；:.3f 小數 3 位
# A/E = 99.30%                     ← :.2% 乘 100 加 % 號，小數 2 位

# %% 6-2
name, d_, ae = "GLM", 0.320321, 0.996107
s = f"{name:6s}| dev = {d_:.5f} | A/E = {ae:.4f}"
assert s == "GLM   | dev = 0.32032 | A/E = 0.9961"
print("6-2 通過")

# %% 7-1
# 2.0 和 6.0
# freq() 每次呼叫都讀「當下」的 self.claims，所以改了屬性，結果跟著變

# %% 7-2
class Portfolio:
    def __init__(self, ps):
        self.ps = ps

    def total_claims(self):
        return sum(p["claims"] for p in self.ps)

    def freq(self):
        total_exp = sum(p["exposure"] for p in self.ps)
        return self.total_claims() / total_exp     # 方法裡呼叫其他方法要加 self.

pf = Portfolio(policies)
assert pf.total_claims() == 3
print("7-2 通過")

# %% 7-3
class Base:
    def __init__(self):
        self.layers = []

class Child(Base):
    def __init__(self, name):
        super().__init__()      # 先讓父類別完成它的初始化
        self.name = name

c = Child("net")
assert c.layers == [] and c.name == "net"
print("7-3 通過")
# 忘了 super().__init__()：c.layers 根本不存在，存取時 AttributeError
# nn.Module 也一樣：沒呼叫 super().__init__()，PyTorch 無法登記你的層和參數

# %% 8-1
# 10 15
# 內層 scale 「記住」了建立它時的 k，這叫 closure
# run() 裡的 offset()、val_dev() 也是這樣讀到 model、net、Xv 等外層變數

# %% 8-2
def make_offset(model):
    def f(log_e, eta):
        return log_e + eta if model == "cann" else log_e
    return f                    # 回傳函式本身，不要加 ()

f_cann, f_ffnn = make_offset("cann"), make_offset("ffnn")
assert f_cann(-0.5, 0.2) == -0.3 and f_ffnn(-0.5, 0.2) == -0.5
print("8-2 通過")

# %% 9-1
# 開始 add
# 結束 add
# 5
# @announce 等價於：add = announce(add)
# @torch.no_grad() 也是一樣的概念：把 val_dev 包起來，執行期間關掉梯度記錄

# %% 10-1
log_e, eta = np.log(0.5), -2.0
mu_right = np.exp(log_e + eta) * 2
assert abs(mu_right - 2 * 0.5 * np.exp(-2.0)) < 1e-12
print("10-1 通過")
# 錯的那行實際算的是 exp(log_e) + (eta * 2) = 0.5 - 4 = -3.5，連正負號都錯

# %% 10-2
y  = np.array([0, 1, 0, 2])
mu = np.array([0.1, 0.4, 0.05, 1.2])
one_line = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))

safe_y     = np.where(y > 0, y, 1)              # y=0 的位置先換成 1，避免 log(0)
ratio_term = y * np.log(safe_y / mu)            # y * log(y/mu)
term       = np.where(y > 0, ratio_term, 0.0)   # y=0 時這項定義為 0
dev        = 2 * np.mean(term - (y - mu))
assert abs(dev - one_line) < 1e-12
print("10-2 通過", round(dev, 5))

# %% 11-1
# rhone_alpes
# 由左到右：strip 去頭尾空白 → lower 轉小寫 → replace 換字元

# %% 11-2
df = pd.DataFrame(policies)
df["group"] = np.where(df["age"] < 30, "young", "adult")

agg = df.groupby("group")[["claims", "exposure"]].sum()
freq_by_group = agg["claims"] / agg["exposure"]
assert abs(freq_by_group["young"] - 2.0) < 1e-12
assert abs(freq_by_group["adult"] - 2 / 2.25) < 1e-12
print("11-2 通過")
print(freq_by_group)

# %% 12
def fake_run(model, seed):
    base = {"ffnn": 0.3075, "cann": 0.3060}[model]
    return base + 0.0005 * ((seed * 7) % 3 - 1)

rows = []
for model in ["ffnn", "cann"]:
    for seed in [1, 2, 3]:
        rows.append({"model": model, "seed": seed, "val_dev": fake_run(model, seed)})

results = pd.DataFrame(rows)
summary = results.groupby("model")["val_dev"].agg(["mean", "std"])
assert len(results) == 6 and list(summary.index) == ["cann", "ffnn"]
print(summary)
print("12 通過，全部完成！")
# 之後真正跑多 seed 時，把 fake_run 換成 run(model, seed=seed)[2]["val"][0] 就能直接用
