"""Задание 4.2: кластеризация белковых последовательностей без учителя
(переписано с нуля).

Что реально в данных (проверено): 24 гомологичные последовательности p53
(ID seq_001..seq_024), train = 17 размеченных (mammal 11, fish 5, other 1),
test = 7 отложенных строк из того же набора. Длины 342-396 а.о., различия —
в основном замены и инделы, поэтому сырой edit distance плохо отражает
сходство: он смешивает инделы с заменами и штрафует разную длину.

Конвейер (метки при обучении не используются):
  1. глобальное попарное выравнивание (Needleman-Wunsch) всех последовательностей
  2. матрица p-distance по выровненным столбцам (несовпадения / сравнимые столбцы)
  3. classical MDS (SMACOF) по p-distance -> 2D евклидово вложение
  4. экспоненциальное отображение exp_0(v) = tanh(|v|/2) * v/|v| -> шар Пуанкаре
  5. иерархическая кластеризация (average linkage) в гиперболическом и евклидовом пространствах
  6. пост-хок ARI/NMI по train-меткам; сравнение kNN-Jaccard и копенетической корреляции
  7. отложенные последовательности назначаются ближайшему train-центроиду в гиперболическом пространстве
Выход: outputs/task4_2_predictions.csv  (sequence_id, cluster)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SEED = 42
N_CLUSTERS = 3
POINCARE_EPS = 1e-6

ROOT = Path(__file__).resolve().parent.parent


def _resolve(cands):
    """Возвращает первый существующий путь из кандидатов."""
    for rel in cands:
        p = ROOT / rel
        if p.exists():
            return p
    return ROOT / cands[0]


TRAIN_FA = _resolve(["dataset/task4_2/train.fasta", "train.fasta"])
TEST_FA = _resolve(["dataset/task4_2/test_features.fasta", "test_features.fasta"])
OUT_DIR = ROOT / "outputs"
OUT_CSV = OUT_DIR / "task4_2_predictions.csv"
FIG_DIR = OUT_DIR / "task4_2_figures"


# --------------------------------------------------------------------------- #
# FASTA
# --------------------------------------------------------------------------- #
def read_fasta(path: Path):
    """Читает FASTA в список (заголовок, последовательность)."""
    rec, header, chunks = [], None, []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    rec.append((header, "".join(chunks)))
                header, chunks = line[1:].strip(), []
            elif header is not None:
                chunks.append(line.strip())
    if header is not None:
        rec.append((header, "".join(chunks)))
    return rec


def split_header(h: str):
    """Делит заголовок на ID и метку label=... (если есть)."""
    parts = h.split()
    label = next((t.split("=", 1)[1] for t in parts if t.startswith("label=")), None)
    return parts[0], label


# --------------------------------------------------------------------------- #
# Глобальное выравнивание (Needleman-Wunsch) -> пара выровненных строк
# --------------------------------------------------------------------------- #
def align(a: str, b: str, match=2, mismatch=-1, gap=-2):
    """Глобальное выравнивание двух последовательностей; возвращает две
    выровненные строки одинаковой длины (с '-' для гэпов)."""
    n, m = len(a), len(b)
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            s = match if ai == b[j - 1] else mismatch
            score[i, j] = max(
                score[i - 1, j - 1] + s,
                score[i - 1, j] + gap,
                score[i, j - 1] + gap,
            )
    # обратный проход (traceback)
    i, j = n, m
    out_a, out_b = [], []
    while i > 0 and j > 0:
        s = match if a[i - 1] == b[j - 1] else mismatch
        if score[i, j] == score[i - 1, j - 1] + s:
            out_a.append(a[i - 1]); out_b.append(b[j - 1]); i -= 1; j -= 1
        elif score[i, j] == score[i - 1, j] + gap:
            out_a.append(a[i - 1]); out_b.append("-"); i -= 1
        else:
            out_a.append("-"); out_b.append(b[j - 1]); j -= 1
    while i > 0:
        out_a.append(a[i - 1]); out_b.append("-"); i -= 1
    while j > 0:
        out_a.append("-"); out_b.append(b[j - 1]); j -= 1
    return "".join(reversed(out_a)), "".join(reversed(out_b))


def p_distance(a_aln: str, b_aln: str) -> float:
    """Доля несовпадений среди сравнимых столбцов (где оба символа — остатки)."""
    compared = mism = 0
    for x, y in zip(a_aln, b_aln):
        if x == "-" or y == "-":
            continue
        compared += 1
        if x != y:
            mism += 1
    return mism / compared if compared else 0.0


def distance_matrix(seqs):
    """Симметричная матрица p-distance по всем парам последовательностей."""
    n = len(seqs)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            aa, bb = align(seqs[i], seqs[j])
            d = p_distance(aa, bb)
            D[i, j] = D[j, i] = d
    return D


# --------------------------------------------------------------------------- #
# Шар Пуанкаре
# --------------------------------------------------------------------------- #
def exp_map_zero(v: np.ndarray, eps: float = POINCARE_EPS) -> np.ndarray:
    """exp_0(v) = tanh(|v|/2) * v/|v| ; переводит евклидовы координаты MDS в шар."""
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.tanh(norm / 2.0) / np.clip(norm, eps, None)
    return v * scale


def hyp_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Попарные гиперболические расстояния в модели Пуанкаре."""
    sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    an = (a ** 2).sum(-1); bn = (b ** 2).sum(-1)
    denom = np.clip(1 - an[:, None], POINCARE_EPS, None) * np.clip(1 - bn[None, :], POINCARE_EPS, None)
    return np.arccosh(np.clip(1 + 2 * sq / denom, 1 + 1e-9, None))


# --------------------------------------------------------------------------- #
# Основной сценарий
# --------------------------------------------------------------------------- #
def main():
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tr = read_fasta(TRAIN_FA)
    te = read_fasta(TEST_FA)
    tr_ids = [split_header(h)[0] for h, _ in tr]
    tr_labels = [split_header(h)[1] for h, _ in tr]
    te_ids = [split_header(h)[0] for h, _ in te]
    tr_seqs = [s for _, s in tr]
    te_seqs = [s for _, s in te]
    all_seqs = tr_seqs + te_seqs
    all_ids = tr_ids + te_ids
    n_tr, n_te = len(tr_seqs), len(te_seqs)
    print(f"train={n_tr} test={n_te}")

    # 1-2. p-distance на основе выравнивания (использует только последовательности, без меток).
    D = distance_matrix(all_seqs)
    print(f"p-distance: min={D[np.triu_indices(len(D),1)].min():.4f} "
          f"max={D[np.triu_indices(len(D),1)].max():.4f}")

    # 3. Classical MDS матрицы p-distance (евклидово целевое пространство).
    mds = MDS(n_components=2, metric="precomputed", init="classical_mds",
              random_state=SEED, n_init=1, max_iter=600, normalized_stress="auto")
    Z_euc = mds.fit_transform(D)

    # 4. Гиперболическое вложение через экспоненциальное отображение в нуле.
    Z_poin = exp_map_zero(Z_euc)

    # 5. Иерархическая кластеризация в обеих геометриях.
    D_hyp = hyp_dist(Z_poin, Z_poin)
    D_euc = squareform(pdist(Z_euc))
    Ztree_hyp = linkage(squareform(D_hyp, checks=False), method="average")
    Ztree_euc = linkage(squareform(D_euc, checks=False), method="average")

    # 6. Пост-хок оценка только на train.
    uniq = sorted({l for l in tr_labels if l})
    lab_to_i = {l: i for i, l in enumerate(uniq)}
    y_true = np.array([lab_to_i[l] for l in tr_labels])

    def evaluate(name, Z):
        """Режет дерево на N_CLUSTERS и считает ARI/NMI против истинных меток."""
        assign = fcluster(Z, t=N_CLUSTERS, criterion="maxclust")
        ari = adjusted_rand_score(y_true, assign[:n_tr])
        nmi = normalized_mutual_info_score(y_true, assign[:n_tr])
        return ari, nmi, assign

    ari_h, nmi_h, assign_h = evaluate("hyp", Ztree_hyp)
    ari_e, nmi_e, assign_e = evaluate("euc", Ztree_euc)

    # метрики сравнения геометрий
    coph_h = float(cophenet(Ztree_hyp, squareform(D_hyp, checks=False))[0])
    coph_e = float(cophenet(Ztree_euc, squareform(D_euc, checks=False))[0])

    def knn_sets(Dm, k=3):
        """Множества k ближайших соседей для каждой точки."""
        out = []
        for row in Dm:
            order = np.argsort(row)
            out.append(set(order[1:k + 1].tolist()))
        return out

    kh, ke = knn_sets(D_hyp), knn_sets(D_euc)
    knn_j = float(np.mean([len(a & b) / len(a | b) for a, b in zip(kh, ke)]))

    print(f"hyperbolic: ARI={ari_h:.3f} NMI={nmi_h:.3f} cophenetic={coph_h:.3f}")
    print(f"euclidean:  ARI={ari_e:.3f} NMI={nmi_e:.3f} cophenetic={coph_e:.3f}")
    print(f"kNN-Jaccard(hyp vs euc) = {knn_j:.3f}")

    # 7. Назначение отложенных последовательностей ближайшему гиперболическому train-центроиду.
    train_clusters = sorted(set(assign_h[:n_tr]))
    centroids = np.stack([
        Z_poin[:n_tr][assign_h[:n_tr] == c].mean(axis=0) for c in train_clusters
    ])
    D_te = hyp_dist(Z_poin[n_tr:], centroids)
    te_clusters = [int(train_clusters[int(np.argmin(row))]) for row in D_te]

    assert len(te_clusters) == n_te
    assert len(set(te_ids)) == n_te
    pd.DataFrame({"sequence_id": te_ids, "cluster": te_clusters}).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV} rows={n_te}")

    # ------------------------- визуализации ------------------------- #
    palette = plt.cm.tab10.colors
    label_color = {l: palette[i % len(palette)] for i, l in enumerate(uniq)}

    # Диск Пуанкаре
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="black", lw=1))
    for l in uniq:
        idx = [i for i in range(n_tr) if tr_labels[i] == l]
        ax.scatter(Z_poin[idx, 0], Z_poin[idx, 1], s=70, color=label_color[l], label=l)
    ax.scatter(Z_poin[n_tr:, 0], Z_poin[n_tr:, 1], s=90, marker="x", color="black", label="held-out")
    for i, sid in enumerate(all_ids):
        ax.annotate(sid.replace("seq_", ""), (Z_poin[i, 0], Z_poin[i, 1]), fontsize=6, alpha=0.6)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal")
    ax.set_title("Диск Пуанкаре: MDS по p-distance (метки — пост-хок)")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG_DIR / "poincare_disk.png", dpi=150); plt.close()

    # Евклидов MDS-scatter
    fig, ax = plt.subplots(figsize=(7, 6))
    for l in uniq:
        idx = [i for i in range(n_tr) if tr_labels[i] == l]
        ax.scatter(Z_euc[idx, 0], Z_euc[idx, 1], s=70, color=label_color[l], label=l)
    ax.scatter(Z_euc[n_tr:, 0], Z_euc[n_tr:, 1], s=90, marker="x", color="black", label="held-out")
    for i, sid in enumerate(all_ids):
        ax.annotate(sid.replace("seq_", ""), (Z_euc[i, 0], Z_euc[i, 1]), fontsize=6, alpha=0.6)
    ax.set_title("Евклидово MDS по p-distance")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG_DIR / "mds_euclidean.png", dpi=150); plt.close()

    # Дендрограммы
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dendrogram(Ztree_hyp, labels=all_ids, ax=axes[0], leaf_rotation=90, leaf_font_size=7)
    axes[0].set_title("Гиперболическая дендрограмма")
    dendrogram(Ztree_euc, labels=all_ids, ax=axes[1], leaf_rotation=90, leaf_font_size=7)
    axes[1].set_title("Евклидова дендрограмма")
    plt.tight_layout(); plt.savefig(FIG_DIR / "dendrograms.png", dpi=150); plt.close()

    print(f"figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
