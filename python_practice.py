# %% [markdown]
# # Python 語法練習（車險專題情境）
# 規則：
#   - 「猜輸出」題：先在註解寫下你的答案，再執行對照
#   - 「動手寫」題：把 ... 或 TODO 換成你的程式碼，執行後要能通過 assert
#   - 卡住超過 5 分鐘再看 python_practice_answers.py

# %% 0. 準備（先執行這格）
import numpy as np
import pandas as pd

policies = [
    {"id": 1, "claims": 0, "exposure": 1.00, "age": 45},
    {"id": 2, "claims": 1, "exposure": 0.50, "age": 23},
    {"id": 3, "claims": 0, "exposure": 0.25, "age": 67},
    {"id": 4, "claims": 2, "exposure": 1.00, "age": 31},
]


# %% ==================== 1. 縮排與範圍 ====================
# 1-1 猜輸出：下面兩段只差在 print 的縮排，各會印出什麼？
total = 0
for p in policies:
    total += p["claims"]
    print("A:", total)

total = 0
for p in policies:
    total += p["claims"]
print("B:", total)
# 你的答案：A 印 ___ 次，最後一次是 ___；B 印 ___ 次，值是 ___

# %% 1-2 動手寫：算出「有理賠的保單」的 exposure 總和（只用 for + if）
claimed_exposure = 0
for p in policies:
   if p["claims"] > 0:
    claimed_exposure += p['exposure']
print(claimed_exposure)

assert claimed_exposure == 1.5, claimed_exposure
print("1-2 通過")


# %% ==================== 2. 多重賦值（tuple unpacking） ====================
# 2-1 猜輸出
a, b = 1, 2
a, b = b, a + b
print(a, b)
# 你的答案：___

# %% 2-2 動手寫：寫一個函式，同時回傳 (總件數, 總暴露, 頻率)，再用一行接住三個值
def summarize(ps):
    total = 0
    total_exposure = 0
    for p in ps:
        total += np.sum(p['claims'])
        total_exposure += np.sum(p['exposure'])
    total_freq = total/total_exposure
    return total,total_exposure,total_freq
n_claims, total_exp, freq = summarize(policies)
assert (n_claims, total_exp) == (3, 2.75)
assert abs(freq - 3 / 2.75) < 1e-12
print("2-2 通過", round(freq, 4))


# %% ==================== 3. list 操作與 * 解包 ====================
# 3-1 猜輸出：+= 和 append 有什麼不同？
x = [1, 2]
x += [3, 4]
y = [1, 2]
y.append([3, 4])
print(x, len(x))
print(y, len(y))
# 你的答案：x = ___ (長度 ___)；y = ___ (長度 ___)

# %% 3-2 猜輸出：* 解包
def show(a, b, c):
    return f"a={a}, b={b}, c={c}"

args = [10, 20, 30]
print(show(*args))
# 你的答案：___
# 想一想：如果寫 show(args) 會發生什麼事？

# %% 3-3 動手寫：模仿 Net 的 __init__，用迴圈組出「層的描述」
# 給定 d_in=40, hidden=(64, 32)，要得到：
# ["Linear(40->64)", "ReLU", "Linear(64->32)", "ReLU"]，且迴圈結束後 d == 32
d_in, hidden = 40, (64, 32)
layers, d = [], d_in
for h in hidden:
    layers += [f"Linear({d}->{h})", "ReLU"]
    d= h

assert layers == ["Linear(40->64)", "ReLU", "Linear(64->32)", "ReLU"], layers
assert d == 32
print("3-3 通過")


# %% ==================== 4. 預設參數與關鍵字參數 ====================
# 4-1 猜輸出
def run(model="ffnn", seed=1, lr=1e-3):
    return f"{model} | seed={seed} | lr={lr}"

print(run())
print(run("cann"))
print(run(seed=5))
print(run("cann", lr=0.01))
# 你的答案（四行）：___

# %% 4-2 動手寫：寫 cap(x, upper=4)，回傳 min(x, upper)，用來截斷 ClaimNb
def cap(x, upper=4):
    return min(x,upper)

assert cap(16) == 4
assert cap(2) == 2
assert cap(1.7, upper=1) == 1
print("4-2 通過")


# %% ==================== 5. 條件運算式（一行 if-else） ====================
# 5-1 動手寫：用「一行」的 if-else，claims > 0 時 label = "claim"，否則 "no claim"
labels = []
for p in policies:
    label = "claim" if p['claims'] > 0 else "no claim"
    labels.append(label)

assert labels == ["no claim", "claim", "no claim", "claim"], labels
print("5-1 通過")

# %% 5-2 動手寫：模仿 offset()。model == "cann" 時回傳 log_e + eta，否則只回傳 log_e
def offset(log_e, eta, model):
    return log_e + eta if model == 'cann' else log_e
assert offset(-0.5, 0.2, "cann") == -0.3
assert offset(-0.5, 0.2, "ffnn") == -0.5
print("5-2 通過")


# %% ==================== 6. f-string 格式 ====================
# 6-1 猜輸出
dev = 0.307441234
ep = 7
print(f"epoch {ep:3d} | val dev = {dev:.5f}")
print(f"{'train':6s}|{0.31965:.3f}")
print(f"A/E = {0.99304:.2%}")
# 你的答案（三行）：___

# %% 6-2 動手寫：印出「GLM   | dev = 0.32032 | A/E = 0.9961」
# 模型名稱佔 6 格靠左、dev 小數 5 位、A/E 小數 4 位
name, d_, ae = "GLM", 0.320321, 0.996107
s = f'{name:6s}| dev = {d_:.5f} | A/E = {ae:.4f}' 

assert s == "GLM   | dev = 0.32032 | A/E = 0.9961", repr(s)
print("6-2 通過")


# %% ==================== 7. class、self、super() ====================
# 7-1 猜輸出
class Policy:
    def __init__(self, claims, exposure):
        self.claims = claims
        self.exposure = exposure

    def freq(self):
        return self.claims / self.exposure

p = Policy(1, 0.5)
print(p.freq())
p.claims = 3
print(p.freq())
# 你的答案：___ 和 ___

# %% 7-2 動手寫：完成 Portfolio
#   - __init__ 收一個 list of dict，存在 self.ps
#   - total_claims() 回傳總件數
#   - freq() 回傳 總件數 / 總暴露（請在 freq 裡呼叫 self.total_claims()）
class Portfolio:
    def __init__(self, ps):
        self.ps = ps

    def total_claims(self):
        return sum(p['claims'] for p in self.ps)

    def freq(self):
        total_exposure = sum(p['exposure'] for p in self.ps)
        return self.total_claims()/total_exposure

pf = Portfolio(policies)
assert pf.total_claims() == 3
assert abs(pf.freq() - 3 / 2.75) < 1e-12
print("7-2 通過")

# %% 7-3 動手寫：繼承與 super()
# Base 已經寫好；請完成 Child，讓 Child("x") 同時有 self.name 和 self.layers
class Base:
    def __init__(self):
        self.layers = []

class Child(Base):
    def __init__(self, name):
        super().__init__()
        self.name = name


c = Child("net")
assert c.layers == [] and c.name == "net"
print("7-3 通過")
# 想一想：如果 Child 裡忘了呼叫 super().__init__()，c.layers 會怎樣？


# %% ==================== 8. 函式裡的函式（closure） ====================
# 8-1 猜輸出
def make_scaler(k):
    def scale(x):
        return x * k
    return scale

double = make_scaler(2)
triple = make_scaler(3)
print(double(5), triple(5))
# 你的答案：___

# %% 8-2 動手寫：make_offset(model) 回傳一個函式 f(log_e, eta)
# model == "cann" 時 f 回傳 log_e + eta，否則回傳 log_e
def make_offset(model):
    ...  # TODO：在裡面定義 f，再 return f

f_cann = make_offset("cann")
f_ffnn = make_offset("ffnn")
assert f_cann(-0.5, 0.2) == -0.3
assert f_ffnn(-0.5, 0.2) == -0.5
print("8-2 通過")


# %% ==================== 9. 裝飾器 ====================
# 9-1 猜輸出：裝飾器就是「把函式包起來，加上額外行為」
def announce(func):
    def wrapper(*args, **kwargs):
        print(f"開始 {func.__name__}")
        result = func(*args, **kwargs)
        print(f"結束 {func.__name__}")
        return result
    return wrapper

@announce
def add(a, b):
    return a + b

print(add(2, 3))
# 你的答案（三行）：___
# 想一想：@announce 等價於哪一行普通程式碼？（提示：add = ...）


# %% ==================== 10. 括號巢狀與拆行 ====================
# 10-1 找錯：下面這行想算 mu = exp(log_e + eta) * 2，但括號放錯了，跑跑看結果哪裡不對
log_e, eta = np.log(0.5), -2.0
mu_wrong = np.exp(log_e) + eta * 2
print(mu_wrong)
# TODO：寫出正確的一行
mu_right = ...
assert abs(mu_right - 2 * 0.5 * np.exp(-2.0)) < 1e-12
print("10-1 通過")

# %% 10-2 動手寫：把這行拆成 3~4 行，每行只做一件事，結果要一樣
y  = np.array([0, 1, 0, 2])
mu = np.array([0.1, 0.4, 0.05, 1.2])
one_line = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))

# TODO：拆開寫
safe_y = ...
ratio_term = ...
term = ...
dev = ...

assert abs(dev - one_line) < 1e-12
print("10-2 通過", round(dev, 5))


# %% ==================== 11. 方法串接與 pandas ====================
# 11-1 猜輸出
s = "  Rhone-Alpes  "
print(s.strip().lower().replace("-", "_"))
# 你的答案：___

# %% 11-2 動手寫：用 pandas，一行串接算出「各年齡組的理賠頻率」
# 年齡組：age < 30 為 "young"，否則 "adult"
# 頻率 = 該組 claims 總和 / exposure 總和
df = pd.DataFrame(policies)
df["group"] = np.where(df["age"] < 30, "young", "adult")

agg = ...  # TODO：df.groupby(...)[...].sum() 這類串接
freq_by_group = ...  # TODO：用 agg 算 claims / exposure

assert abs(freq_by_group["young"] - 2.0) < 1e-12
assert abs(freq_by_group["adult"] - 2 / 2.25) < 1e-12
print("11-2 通過")
print(freq_by_group)


# %% ==================== 12. 綜合題：多 seed 結果表 ====================
# 假裝你跑了 FFNN 和 CANN 各 3 個 seed，fake_run 回傳 val deviance
def fake_run(model, seed):
    base = {"ffnn": 0.3075, "cann": 0.3060}[model]
    return base + 0.0005 * ((seed * 7) % 3 - 1)

# TODO：
#   1. 用兩層 for 迴圈（model in ["ffnn","cann"]、seed in [1,2,3]），
#      把每次結果存成 dict {"model":..., "seed":..., "val_dev":...}，append 進 rows
#   2. 轉成 DataFrame
#   3. 用 groupby 算出每個 model 的 val_dev 平均與標準差，存成 summary
rows = []
...

results = ...
summary = ...

assert len(results) == 6
assert list(summary.index) == ["cann", "ffnn"]
print(summary)
print("12 通過，全部完成！")
