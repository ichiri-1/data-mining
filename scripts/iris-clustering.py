"""
# 課題内容
添付したiris.csvを用いて、k-means法、k-means++法を用いてクラスタリングしなさい。
また、クロスバリデーションにより、各手法の精度を比較しなさい。締め切りは7/23 8:45です。

k-means++法は、以下のように初期クラスタ重心を選ぶとする。
1.初期クラスタ中心1つをランダムに1つ選択する。C1とする。
2.各インスタンスXiと最も近いクラスタ中心の距離をD(Xi)とし、確率D(Xi)/ΣD(Xk)に基づいてインスタンスからクラスタ中心Cnを選ぶ。
3.必要数のクラスタ中心が得られるまで、上記の作業を繰り返す。

データのクラス数は3であるので、クラスタ数はk=3とする。
データ数は150である。各クラスを5分割し、うち40個ずつを学習データとし、10個ずつをテストデータとする。
学習データとテストデータの分け方を5通り行い、クロスバリデーションにより精度の平均を求める。
精度は、テストデータが正しく分類された割合とする。

ツールやライブラリは何を使っても良い。使わなくても良い。
(使用したツール等が分かるようにしてください。）
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


# 1. データの読み込み

df = pd.read_csv("data/iris.csv", header=None)

# 先頭4列が特徴量、最後の列がクラス
X = df.iloc[:, :4].to_numpy(dtype=float)
class_names = df.iloc[:, 4].to_numpy()

# クラス名を0, 1, 2に変換
encoder = LabelEncoder()
y = encoder.fit_transform(class_names)


# 2. k-means++による初期重心選択

def initialize_kmeans_plus_plus(
    X_train: np.ndarray,
    k: int,
    random_state: int,
) -> np.ndarray:
    """D(Xi) / ΣD(Xk) で初期重心を選択する。"""

    rng = np.random.default_rng(random_state)

    # 1個目の重心をランダムに選ぶ
    first_index = rng.integers(len(X_train))
    centers = [X_train[first_index]]

    while len(centers) < k:
        current_centers = np.asarray(centers)

        # 各データから各重心までのユークリッド距離
        distances = np.linalg.norm(
            X_train[:, None, :] - current_centers[None, :, :],
            axis=2,
        )

        # 各データについて、最も近い重心までの距離D(Xi)
        nearest_distances = distances.min(axis=1)

        # 課題指定の確率 D(Xi) / ΣD(Xk)
        probabilities = nearest_distances / nearest_distances.sum()

        next_index = rng.choice(
            len(X_train),
            p=probabilities,
        )

        centers.append(X_train[next_index])

    return np.asarray(centers)


# 3. クラスタ番号と正解クラスを対応付ける

def make_cluster_mapping(
    y_true: np.ndarray,
    cluster_ids: np.ndarray,
    k: int,
) -> dict[int, int]:
    """
    クラスタ0, 1, 2を、正解クラス0, 1, 2に対応付ける。
    学習データ上で正解数が最大になる対応を採用する。
    """

    matrix = confusion_matrix(
        y_true,
        cluster_ids,
        labels=np.arange(k),
    )

    # 正解数を最大化する組合せを求める
    class_ids, assigned_cluster_ids = linear_sum_assignment(-matrix)

    return {
        cluster_id: class_id
        for class_id, cluster_id
        in zip(class_ids, assigned_cluster_ids)
    }


# 4. 多数シードでの初期化（inertia最小の解を採用）

N_INIT = 20  # 各フォールドでの初期化試行回数


def fit_best(method: str, X_train: np.ndarray, base_seed: int) -> KMeans:
    """
    N_INIT通りの初期化で学習し、inertia(クラスタ内平方和)が最小の
    モデルを採用する。1回の初期化の運による結果の振れを抑える。
    """

    best_model: KMeans | None = None

    for i in range(N_INIT):
        seed = base_seed * 1000 + i

        if method == "k-means":
            # 通常のk-means：初期重心をランダムに選択
            init = "random"

        elif method == "k-means++":
            # 課題指定の方法で初期重心を選択
            init = initialize_kmeans_plus_plus(X_train, k=3, random_state=seed)

        else:
            raise ValueError(f"不明な手法です: {method}")

        model = KMeans(n_clusters=3, init=init, n_init=1, random_state=seed)
        model.fit(X_train)

        if best_model is None or model.inertia_ < best_model.inertia_:
            best_model = model

    return best_model


# 5. 5分割クロスバリデーション

def cross_validate(method: str) -> list[float]:
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scores = []

    for fold, (train_indices, test_indices) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        X_train = X[train_indices]
        y_train = y[train_indices]

        X_test = X[test_indices]
        y_test = y[test_indices]

        # N_INIT通りの初期化のうち、inertia最小のモデルを採用する
        model = fit_best(method, X_train, base_seed=fold)

        # 学習データでのクラスタ割り当て
        train_clusters = model.labels_

        # クラスタ番号とクラス番号を対応付ける
        mapping = make_cluster_mapping(
            y_train,
            train_clusters,
            k=3,
        )

        # テストデータを学習済み重心に割り当てる
        test_clusters = model.predict(X_test)

        y_pred = np.array([
            mapping[cluster_id]
            for cluster_id in test_clusters
        ])

        accuracy = accuracy_score(y_test, y_pred)
        scores.append(accuracy)

    return scores


# 6. 両手法の実行と表示

results = {}

for method in ["k-means", "k-means++"]:
    results[method] = cross_validate(method)

result_df = pd.DataFrame(
    results,
    index=[f"Fold {i}" for i in range(1, 6)],
)

result_df.loc["平均"] = result_df.mean()

# パーセント表示
print((result_df * 100).round(2))