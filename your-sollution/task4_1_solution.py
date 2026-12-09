"""Задание 4.1: классификация генетических популяций с учителем
графовым классификатором GCN.

Фактическая раскладка рабочей папки:
    train.txt            sample_id gender population <10101 нуклеотидных токенов>
    test_features.txt    sample_id gender <10101 нуклеотидных токенов>
Выход:
    outputs/task4_1_predictions.csv   sample_id,prediction

GCN реализован через torch.sparse (PyTorch Geometric не требуется):
нормализованная матрица смежности A_hat = D^-1/2 (A + I) D^-1/2,
слой = ReLU(A_hat X W).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import Normalizer

# --------------------------------------------------------------------------- #
# Конфигурация
# --------------------------------------------------------------------------- #
SEED = 42
K_NEIGHBORS = 5
PCA_DIM = 256            # понижение размерности перед kNN и входом GCN
HIDDEN = 64
DROPOUT = 0.5
LR = 0.01
WEIGHT_DECAY = 5e-4
MAX_EPOCHS = 400
PATIENCE = 60            # ранняя остановка по validation macro F1
VAL_FRAC = 0.15
TEST_FRAC = 0.15

ROOT = Path(__file__).resolve().parent.parent


def _resolve(rel_candidates):
    """Возвращает первый существующий путь из кандидатов."""
    for rel in rel_candidates:
        p = ROOT / rel
        if p.exists():
            return p
    return ROOT / rel_candidates[0]


TRAIN_TXT = _resolve(["dataset/task4_1/train.txt", "train.txt"])
TEST_TXT = _resolve(["dataset/task4_1/test_features.txt", "test_features.txt"])
OUT_DIR = ROOT / "outputs"
OUT_CSV = OUT_DIR / "task4_1_predictions.csv"
FIG_DIR = OUT_DIR / "task4_1_figures"

NUC_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def set_seed(seed: int) -> None:
    """Фиксирует все источники случайности."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# 1. Парсинг + one-hot кодирование (метки теста нигде не используются)
# --------------------------------------------------------------------------- #
def parse_txt(path: Path, has_label: bool):
    """Читает train/test txt: ID, пол, (метка), нуклеотиды."""
    ids, genders, labels, rows = [], [], [], []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            ids.append(parts[0])
            genders.append(int(parts[1]))
            if has_label:
                labels.append(parts[2])
                nuc = parts[3:]
            else:
                labels.append(None)
                nuc = parts[2:]
            rows.append(nuc)
    return ids, np.array(genders), labels, rows


def one_hot_encode(rows, n_positions: int) -> np.ndarray:
    """rows: list[list[str]] -> (N, n_positions*4) float32 one-hot матрица."""
    x = np.zeros((len(rows), n_positions * 4), dtype=np.float32)
    for i, row in enumerate(rows):
        if len(row) != n_positions:
            raise ValueError(f"В строке {i} {len(row)} токенов, ожидалось {n_positions}")
        for j, nt in enumerate(row):
            idx = NUC_TO_IDX.get(nt.upper())
            if idx is None:
                raise ValueError(f"Неожиданный нуклеотид {nt!r} в строке {i}, позиция {j}")
            x[i, j * 4 + idx] = 1.0
    return x


# --------------------------------------------------------------------------- #
# 2. Граф генетического сходства kNN по train+test
# --------------------------------------------------------------------------- #
def build_knn_edge_index(x_all: np.ndarray, k: int):
    """Строит неориентированный kNN-граф по объединённой матрице признаков."""
    a = kneighbors_graph(
        x_all, n_neighbors=k, mode="connectivity", include_self=False, n_jobs=-1
    )
    a = a.maximum(a.T)  # симметризация: i->j или j->i становится неориентированным ребром
    a = a.tocoo()
    edge_index = np.vstack([a.row, a.col])
    return edge_index, a.shape[0], a.nnz


def sparse_normalized_adj(edge_index: np.ndarray, n: int) -> torch.Tensor:
    """A_hat = D^-1/2 (A + I) D^-1/2 как разреженный COO-тензор."""
    rows = np.concatenate([edge_index[0], np.arange(n)])
    cols = np.concatenate([edge_index[1], np.arange(n)])
    vals = np.ones(len(rows), dtype=np.float32)
    # сворачиваем дублирующиеся направленные рёбра
    adj = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([rows, cols]), dtype=torch.long),
        torch.tensor(vals),
        size=(n, n),
    ).coalesce()
    idx = adj.indices()
    v = torch.ones(idx.shape[1], dtype=torch.float32)
    deg = torch.zeros(n).scatter_add_(0, idx[0], v).clamp(min=1.0)
    dinv = deg.pow(-0.5)
    norm_vals = dinv[idx[0]] * dinv[idx[1]]
    return torch.sparse_coo_tensor(idx, norm_vals, size=(n, n)).coalesce()


# --------------------------------------------------------------------------- #
# 3. Минимальный GCN
# --------------------------------------------------------------------------- #
class GCNLayer(nn.Module):
    """Один слой GCN: A_hat @ (X W)."""
    def __init__(self, in_dim: int, out_dim: int, adj_hat: torch.Tensor):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.register_buffer("adj_hat", adj_hat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lin(x)
        return torch.sparse.mm(self.adj_hat, x)


class GCN(nn.Module):
    """Двухслойный GCN: ReLU -> dropout -> линейный выход."""
    def __init__(self, in_dim: int, hidden: int, n_classes: int, adj_hat: torch.Tensor):
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hidden, adj_hat)
        self.gc2 = GCNLayer(hidden, n_classes, adj_hat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.gc2(x)


# --------------------------------------------------------------------------- #
# 4. Визуализация
# --------------------------------------------------------------------------- #
def _neighborhood_nodes(edge_index, n, size=100, seed=SEED):
    """BFS-окрестность вокруг случайного узла; добирает случайными при нехватке."""
    rng = np.random.RandomState(seed)
    adj = {}
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    start = int(rng.randint(n))
    chosen, frontier = {start}, [start]
    while frontier and len(chosen) < size:
        nxt = []
        for u in frontier:
            for v in adj.get(u, ()):
                if v not in chosen:
                    chosen.add(v)
                    nxt.append(v)
                    if len(chosen) >= size:
                        break
            if len(chosen) >= size:
                break
        frontier = nxt
    while len(chosen) < size:
        chosen.add(int(rng.randint(n)))
    return np.array(sorted(chosen))


def plot_subgraph(edge_index, labels_full, n_train, n, path: Path):
    """Рисует связный подграф из ~100 узлов, окрашенный по популяциям."""
    idx = _neighborhood_nodes(edge_index, n, size=min(100, n))
    remap = {old: new for new, old in enumerate(idx)}
    sub_edges = [
        (remap[u], remap[v])
        for u, v in zip(edge_index[0], edge_index[1])
        if u in remap and v in remap and u < v
    ]
    g = nx.Graph()
    g.add_nodes_from(range(len(idx)))
    g.add_edges_from(sub_edges)
    palette = plt.cm.tab10.colors
    classes = sorted({l for l in labels_full if l is not None})
    color_map = {c: palette[i % len(palette)] for i, c in enumerate(classes)}
    node_colors = []
    for old in idx:
        lab = labels_full[old]
        node_colors.append(color_map[lab] if lab is not None else (0.8, 0.8, 0.8))
    pos = nx.kamada_kawai_layout(g)
    sizes = [20 + 18 * np.log1p(min(d, 12)) for _, d in g.degree()]
    plt.figure(figsize=(8, 8))
    nx.draw_networkx_edges(g, pos, alpha=0.35, width=0.7)
    nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=sizes)
    handles = [plt.Line2D([], [], marker="o", ls="", color=color_map[c], label=c) for c in classes]
    handles.append(plt.Line2D([], [], marker="o", ls="", color=(0.8, 0.8, 0.8), label="test"))
    plt.legend(handles=handles, loc="best", fontsize=8)
    plt.title("Подграф генетического сходства kNN (100 узлов)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_curves(train_f1, val_f1, path: Path):
    """Кривые macro F1 на обучении и валидации."""
    plt.figure(figsize=(7, 4))
    plt.plot(train_f1, label="train macro F1")
    plt.plot(val_f1, label="val macro F1")
    plt.xlabel("эпоха")
    plt.ylabel("macro F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(cm, classes, path: Path):
    """Матрица ошибок на тестовой маске."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("предсказано")
    ax.set_ylabel("истинно")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Матрица ошибок на тесте")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------- #
# Основной сценарий
# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tr_ids, tr_gender, tr_labels, tr_rows = parse_txt(TRAIN_TXT, has_label=True)
    te_ids, te_gender, _, te_rows = parse_txt(TEST_TXT, has_label=False)
    n_positions = len(tr_rows[0])
    print(f"train={len(tr_rows)}  test={len(te_rows)}  positions={n_positions}")

    x_train = one_hot_encode(tr_rows, n_positions)
    x_test = one_hot_encode(te_rows, n_positions)
    x_all = np.vstack([x_train, x_test])
    n_train, n_test = len(x_train), len(x_test)
    n = n_train + n_test

    # Лёгкое понижение размерности для kNN и входа GCN.
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=min(PCA_DIM, x_all.shape[1] - 1), random_state=SEED)
    x_all_red = svd.fit_transform(x_all).astype(np.float32)
    x_all_red = Normalizer().fit_transform(x_all_red).astype(np.float32)
    print(f"reduced features: {x_all_red.shape[1]}  explained var={svd.explained_variance_ratio_.sum():.3f}")

    # Метки: кодируются только по train (меток теста не существует).
    classes = sorted(set(tr_labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_train = np.array([cls_to_idx[l] for l in tr_labels], dtype=np.int64)
    y_all = np.full(n, -1, dtype=np.int64)
    y_all[:n_train] = y_train

    # Граф генетического сходства по train+test.
    edge_index, _, nnz = build_knn_edge_index(x_all_red, K_NEIGHBORS)
    print(f"graph: nodes={n}  edges(directed)={nnz}  k={K_NEIGHBORS}")
    adj_hat = sparse_normalized_adj(edge_index, n)

    # Стратифицированные маски train/val/test только на размеченных узлах.
    idx_all = np.arange(n_train)
    idx_trainval, idx_test, y_tv, _ = train_test_split(
        idx_all, y_train, test_size=TEST_FRAC, stratify=y_train, random_state=SEED
    )
    idx_train, idx_val, _, _ = train_test_split(
        idx_trainval, y_tv, test_size=VAL_FRAC / (1 - TEST_FRAC),
        stratify=y_tv, random_state=SEED,
    )
    train_mask = torch.zeros(n, dtype=torch.bool); train_mask[idx_train] = True
    val_mask = torch.zeros(n, dtype=torch.bool); val_mask[idx_val] = True
    test_mask = torch.zeros(n, dtype=torch.bool); test_mask[idx_test] = True
    print(f"masks: train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    # Веса классов для компенсации дисбаланса.
    freq = np.bincount(y_train, minlength=len(classes)).astype(np.float64)
    class_weights = torch.tensor((freq.sum() / (len(classes) * freq)), dtype=torch.float32)
    print("class counts:", dict(zip(classes, freq.astype(int))), "weights:", class_weights.tolist())

    x_t = torch.tensor(x_all_red)
    y_t = torch.tensor(y_all)
    model = GCN(x_all_red.shape[1], HIDDEN, len(classes), adj_hat)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    best_val, best_state, bad = -1.0, None, 0
    train_curve, val_curve = [], []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        out = model(x_t)
        loss = loss_fn(out[train_mask], y_t[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(x_t)
            tr_f1 = f1_score(
                y_t[train_mask].numpy(), out[train_mask].argmax(1).numpy(), average="macro"
            )
            va_f1 = f1_score(
                y_t[val_mask].numpy(), out[val_mask].argmax(1).numpy(), average="macro"
            )
        train_curve.append(tr_f1); val_curve.append(va_f1)
        if va_f1 > best_val + 1e-6:
            best_val, bad = va_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"early stop at epoch {epoch}, best val macro F1={best_val:.4f}")
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x_t)
        pred_all = logits.argmax(1).numpy()

    y_true = y_t[test_mask].numpy()
    y_pred = pred_all[test_mask.numpy()]
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print(f"\nTEST accuracy={acc:.4f}  macro F1={macro_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    # Визуализации.
    labels_full = [l for l in tr_labels] + [None] * n_test
    plot_subgraph(edge_index, labels_full, n_train, n, FIG_DIR / "knn_subgraph_100.png")
    plot_curves(train_curve, val_curve, FIG_DIR / "f1_curves.png")
    plot_confusion(cm, classes, FIG_DIR / "confusion_matrix.png")
    print(f"figures -> {FIG_DIR}")

    # Предсказания для отложенного test_features.txt (ровно одна строка на каждый ID).
    test_pred = pred_all[n_train:n_train + n_test]
    test_labels_pred = [classes[i] for i in test_pred]
    assert len(test_labels_pred) == len(te_ids), "prediction count mismatch"
    assert len(set(te_ids)) == len(te_ids), "duplicate test ids"
    out_df = pd.DataFrame({"sample_id": te_ids, "prediction": test_labels_pred})
    out_df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}  rows={len(out_df)}")


if __name__ == "__main__":
    main()
