"""
load_elliptic.py
----------------
Funções de carregamento do dataset Elliptic no formato do PC-GNN.
Coloque este arquivo em  src/load_elliptic.py  dentro do repositório PC-GNN.

O PC-GNN chama  load_data()  em  src/utils.py. Para usar o Elliptic,
basta chamar  load_elliptic_data()  no lugar e passar os dados para o
mesmo pipeline.

Como usar: veja as instruções no final deste arquivo.
"""

import pickle
import numpy as np
import torch


def load_elliptic_data(data_dir="./data", train_ratio=0.4, test_ratio=0.67, seed=72):
    """
    Carrega o dataset Elliptic pré-processado e retorna no mesmo formato
    que load_data() do PC-GNN retorna para YelpChi/Amazon.

    Retorna
    -------
    feat_data   : np.ndarray  (N, F)
    labels      : np.ndarray  (N,)   int
    train_idx   : list
    valid_idx   : list
    test_idx    : list
    adj_lists   : list de 3 listas de adjacência (dict de sets)
    """
    np.random.seed(seed)

    # ── Carregar features e labels ───────────────────────────────────────────
    feat_data = np.load(f"{data_dir}/elliptic_feat.npy")
    labels    = np.load(f"{data_dir}/elliptic_labels.npy")
    N = len(labels)

    # ── Carregar listas de adjacência ────────────────────────────────────────
    adj_lists = []
    for rel in ["r1", "r2", "r3"]:
        with open(f"{data_dir}/elliptic_{rel}_adjlists.pickle", "rb") as f:
            adj_lists.append(pickle.load(f))

    # ── Split treino / validação / teste ─────────────────────────────────────
    # Mesma lógica do PC-GNN original
    idx = np.arange(N)
    np.random.shuffle(idx)

    train_end = int(N * train_ratio)
    valid_end = int(N * (train_ratio + (1 - train_ratio) * (1 - test_ratio)))

    train_idx = idx[:train_end].tolist()
    valid_idx = idx[train_end:valid_end].tolist()
    test_idx  = idx[valid_end:].tolist()

    pos_total = labels.sum()
    print(f"Run on elliptic, positive/total num: {pos_total}/{N}, "
          f"train num {len(train_idx)}, valid num {len(valid_idx)}, "
          f"test num {len(test_idx)}, "
          f"test positive num {labels[test_idx].sum()}")

    return feat_data, labels, train_idx, valid_idx, test_idx, adj_lists