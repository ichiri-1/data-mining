from pathlib import Path
import pandas as pd

"""csv読み取り"""
DATA_PATH = Path("data/weather.csv")

df = pd.read_csv(DATA_PATH)

# print(df)
# print(df.dtypes)

"""データ前処理"""
# playを0/1に変換する
df["play_binary"] = df["play"].map({
    "no": 0,
    "yes": 1
})

# 説明変数
X = df[["temperature", "humidity"]].astype(float)

# 目的変数
y = df["play_binary"].astype(int)

# print(X)
# print(y)

"""ロジスティック回帰モデルの学習"""
import statsmodels.api as sm

# 切片 const を追加
X_const = sm.add_constant(X)

# ロジスティック回帰モデル
model = sm.Logit(y, X_const)

# 最尤推定で学習
result = model.fit()

# print(result.summary())

"""ロジットの回帰式の出力"""
params = result.params

b0 = params["const"]
b1 = params["temperature"]
b2 = params["humidity"]

# print("切片:", b0)
# print("temperature の係数:", b1)
# print("humidity の係数:", b2)

# print(
#     f"log(p/(1-p)) = {b0:.4f} "
#     f"+ ({b1:.4f}) * temperature "
#     f"+ ({b2:.4f}) * humidity"
# )

"""予測確率を計算"""
pred_prob = result.predict(X_const)

df_result = df.copy()
df_result["pred_prob_yes"] = pred_prob
df_result["predicted_play"] = pred_prob.map(
    lambda p: "yes" if p >= 0.5 else "no"
)

# print(df_result[["temperature", "humidity", "play", "pred_prob_yes", "predicted_play"]])


"""散布図と分類境界の図作成"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# 係数
b0 = result.params["const"]
b1 = result.params["temperature"]
b2 = result.params["humidity"]

fig, ax = plt.subplots(figsize=(7, 5))

# playごとに散布図を描く
for label, group in df.groupby("play"):
    ax.scatter(
        group["temperature"],
        group["humidity"],
        label=f"play={label}",
        s=60
    )

# 分類境界: b0 + b1 * temperature + b2 * humidity = 0
temp_min = df["temperature"].min() - 3
temp_max = df["temperature"].max() + 3
temp_values = np.linspace(temp_min, temp_max, 200)

humidity_boundary = -(b0 + b1 * temp_values) / b2

ax.plot(temp_values, humidity_boundary, label="p=0.5 boundary")

ax.set_xlabel("Temperature")
ax.set_ylabel("Humidity")
ax.set_title("Weather data and logistic regression boundary")
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.savefig(FIG_DIR / "scatter_boundary.png", dpi=300)
plt.show()

"""ヒートマップ"""
# グリッドを作成
temp_grid = np.linspace(df["temperature"].min() - 3, df["temperature"].max() + 3, 200)
hum_grid = np.linspace(df["humidity"].min() - 5, df["humidity"].max() + 5, 200)

TT, HH = np.meshgrid(temp_grid, hum_grid)

# ロジット z = b0 + b1*T + b2*H
Z = b0 + b1 * TT + b2 * HH

# シグモイド関数で確率に変換
P = 1 / (1 + np.exp(-Z))

fig, ax = plt.subplots(figsize=(7, 5))

image = ax.imshow(
    P,
    origin="lower",
    extent=(
        temp_grid.min(),
        temp_grid.max(),
        hum_grid.min(),
        hum_grid.max(),
    ),
    aspect="auto"
)

plt.colorbar(image, ax=ax, label="Predicted probability of play=yes")

# 元データを重ねる
for label, group in df.groupby("play"):
    ax.scatter(
        group["temperature"],
        group["humidity"],
        label=f"play={label}",
        edgecolors="black",
        s=50
    )

# p=0.5の境界線
ax.contour(TT, HH, P, levels=[0.5], linewidths=2)

ax.set_xlabel("Temperature")
ax.set_ylabel("Humidity")
ax.set_title("Predicted probability surface")
ax.legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "probability_surface.png", dpi=300)
plt.show()

"""予測確率の可視化"""
fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(len(df_result))

ax.scatter(x, df_result["pred_prob_yes"], label="p(play=yes)")
ax.axhline(0.5, linestyle="--", label="threshold = 0.5")

ax.set_xticks(x)
ax.set_xticklabels([str(i + 1) for i in x])

ax.set_xlabel("Instance number")
ax.set_ylabel("Predicted probability")
ax.set_title("Predicted probability for each instance")
ax.set_ylim(-0.05, 1.05)
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.savefig(FIG_DIR / "predicted_probability.png", dpi=300)
plt.show()

"""正解率の確認"""
pred_binary = (df_result["pred_prob_yes"] >= 0.5).astype(int)

accuracy = (pred_binary == y).mean()

print("Accuracy:", accuracy)