"""
k-means++ の利点をレポート用に可視化する。

左図: 初期化の試行回数を増やしたとき、最適クラスタリング(inertia最小)に
      到達できる確率。k-means++ のほうが少ない試行で1.0に近づく。
左図: 1回の初期化で得られる inertia の分布。ランダム初期化は高inertia側に
      裾を引く(=悪い局所解に落ちる)が、k-means++ は低inertia側に集中する。

使用ツール: numpy, pandas, scikit-learn(KMeans), matplotlib
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.cluster import KMeans

# 日本語フォント（IPAexGothic）を登録
for _fp in ("/mnt/c/texlive/2025/texmf-dist/fonts/truetype/public/ipaex/ipaexg.ttf",):
    if Path(_fp).exists():
        fm.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# ---- 配色・体裁（データビズ指針の検証済みパレット） -------------------------
C_PP = "#2a78d6"      # k-means++ : 青
C_RAND = "#eb6834"    # k-means(random) : オレンジ
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 11,
})

K = 3
N_RUNS = 2000        # 各手法の単発試行回数
N_MAX = 20           # 「試行回数」軸の上限


def initialize_kmeans_plus_plus(X, k, rng):
    """課題指定の D(Xi)/ΣD(Xk) による初期重心選択。"""
    centers = [X[rng.integers(len(X))]]
    while len(centers) < k:
        c = np.asarray(centers)
        d = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2).min(axis=1)
        centers.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.asarray(centers)


# ---- データ ----------------------------------------------------------------
df = pd.read_csv("data/iris.csv", header=None)
X = df.iloc[:, :4].to_numpy(dtype=float)

# ---- 各手法を N_RUNS 回、単発で回して inertia を集める ----------------------
inertia = {"k-means (random)": [], "k-means++": []}
for seed in range(N_RUNS):
    m1 = KMeans(K, init="random", n_init=1, random_state=seed).fit(X)
    inertia["k-means (random)"].append(m1.inertia_)

    init = initialize_kmeans_plus_plus(X, K, np.random.default_rng(seed))
    m2 = KMeans(K, init=init, n_init=1, random_state=seed).fit(X)
    inertia["k-means++"].append(m2.inertia_)

inertia = {k: np.array(v) for k, v in inertia.items()}

# 大域最適 = 全試行での最小 inertia。相対許容 0.1% で「到達」を判定
opt = min(v.min() for v in inertia.values())
tol = opt * 1.001
p_success = {k: (v <= tol).mean() for k, v in inertia.items()}

# 試行を n 回行い、少なくとも1回最適に届く確率 = 1-(1-p)^n
n_axis = np.arange(1, N_MAX + 1)
prob_curve = {k: 1 - (1 - p) ** n_axis for k, p in p_success.items()}

# 未到達確率 = (1-p)^n （小さいほど良い）
fail_curve = {k: (1 - p) ** n_axis for k, p in p_success.items()}

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)
subtitle = (f"iris, k={K}, 各{N_RUNS}回試行　"
            f"1回で最適に届く確率: ++ {p_success['k-means++']:.0%}／"
            f"random {p_success['k-means (random)']:.0%}")

# ---- 図1: 少ない試行で最適解に届く（対数目盛） ------------------------------
fig1, axL = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)

for name, color in [("k-means++", C_PP), ("k-means (random)", C_RAND)]:
    axL.plot(n_axis, fail_curve[name], color=color, lw=2,
             marker="o", ms=5, label=name)
axL.set_yscale("log")
axL.set_xlabel("初期化の試行回数 n")
axL.set_ylabel("最適解に到達できない確率  (1-p)^n")
axL.set_title("少ない試行で最適解に届く（下ほど良い）",
              color=INK, fontsize=12, pad=10)
axL.set_xlim(1, N_MAX)
axL.set_xticks([1, 5, 10, 15, 20])
axL.grid(True, which="both", color=GRID, lw=0.8)
axL.set_axisbelow(True)
for s in ("top", "right"):
    axL.spines[s].set_visible(False)
axL.legend(frameon=False, loc="lower left")
# 代表点で差を注記
n_mark = 5
ratio = fail_curve["k-means (random)"][n_mark - 1] / fail_curve["k-means++"][n_mark - 1]
axL.annotate(
    f"n={n_mark} で random は\n++ の約{ratio:.0f}倍 失敗しやすい",
    xy=(n_mark, fail_curve["k-means (random)"][n_mark - 1]),
    xytext=(8, fail_curve["k-means (random)"][n_mark - 1] * 120),
    color=INK2, fontsize=9,
    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1),
)
fig1.suptitle(subtitle, color=INK2, fontsize=9.5)

out1 = FIG_DIR / "kmeanspp_efficiency.png"
fig1.savefig(out1, dpi=300, bbox_inches="tight")

# ---- 図2: 悪い局所解に落ちにくい（inertia 分布・軸破断） --------------------
fig2 = plt.figure(figsize=(6.2, 4.6), constrained_layout=True)
gs = fig2.add_gridspec(1, 2, width_ratios=[1.0, 1.5], wspace=0.06)
axRg = fig2.add_subplot(gs[0])                  # 最適解付近を拡大
axRb = fig2.add_subplot(gs[1], sharey=axRg)     # 悪い局所解付近を拡大

bins = np.linspace(78.4, 145.9, 340)
for name, color in [("k-means++", C_PP), ("k-means (random)", C_RAND)]:
    for ax in (axRg, axRb):
        ax.hist(inertia[name], bins=bins, color=color, alpha=0.55,
                label=name, edgecolor=color, linewidth=0)

axRg.set_xlim(78.5, 79.4)      # 最適解（良い解）
axRb.set_xlim(142.3, 145.9)    # 悪い局所解
axRg.axvline(opt, color=MUTED, lw=1, ls="--")
axRg.text(opt, axRg.get_ylim()[1] * 0.97, " 最適", color=INK2,
          fontsize=9, va="top", ha="left")
axRb.annotate("悪い局所解\n(inertia が約1.8倍)", xy=(143.0, 165),
              color=INK2, fontsize=9, ha="left", va="bottom")

# 破断の体裁
axRg.spines["right"].set_visible(False)
axRb.spines["left"].set_visible(False)
axRb.tick_params(labelleft=False, left=False)
for ax in (axRg, axRb):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
d = 0.015
axRg.plot((1 - d, 1 + d), (-d, d), transform=axRg.transAxes,
          color=MUTED, lw=1, clip_on=False)
axRb.plot((-d * 1.5, d * 1.5), (-d, d), transform=axRb.transAxes,
          color=MUTED, lw=1, clip_on=False)

axRg.set_ylabel(f"頻度（全{N_RUNS}回中）")
axRb.legend(frameon=False, loc="upper right")
axRg.set_title("悪い局所解に落ちにくい", color=INK, fontsize=12,
               pad=10, loc="left")
axRg.annotate("1回の初期化で得た inertia（小さいほど良い）", xy=(0.62, -0.13),
              xycoords="axes fraction", color=INK2, fontsize=11,
              ha="center", va="top", annotation_clip=False)
fig2.suptitle(subtitle, color=INK2, fontsize=9.5)

out2 = FIG_DIR / "kmeanspp_robustness.png"
fig2.savefig(out2, dpi=300, bbox_inches="tight")

print(f"saved: {out1}")
print(f"saved: {out2}")
print(f"最適inertia={opt:.3f}  1回成功率: "
      f"++={p_success['k-means++']:.1%}, random={p_success['k-means (random)']:.1%}")
