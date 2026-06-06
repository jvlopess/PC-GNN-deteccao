import os
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

RAW_DIR  = "data/elliptic_raw/elliptic_bitcoin_dataset"
OUT_DIR  = "data"
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Carregar arquivos brutos ──────────────────────────────────────────────
print("Carregando arquivos brutos...")

feat_path  = os.path.join(RAW_DIR, "elliptic_txs_features.csv")
edge_path  = os.path.join(RAW_DIR, "elliptic_txs_edgelist.csv")
label_path = os.path.join(RAW_DIR, "elliptic_txs_classes.csv")

# Features: primeira coluna = txId, sem cabeçalho de coluna no CSV original
feat_df = pd.read_csv(feat_path, header=None)
feat_df.rename(columns={0: "txId"}, inplace=True)

# Labels: txId, class  (1=ilícito, 2=lícito, "unknown"=não rotulado)
label_df = pd.read_csv(label_path)

# Edges: txId1, txId2
edge_df = pd.read_csv(edge_path)

print(f"  Nós com features : {len(feat_df)}")
print(f"  Nós com labels   : {len(label_df)}")
print(f"  Arestas          : {len(edge_df)}")

# ── 2. Manter apenas nós rotulados (classe 1 ou 2) ──────────────────────────
print("\nFiltrando nós rotulados...")

label_df = label_df[label_df["class"] != "unknown"].copy()
label_df["class"] = label_df["class"].astype(int)

# Mapeia: 1 (ilícito/fraude) -> 1,  2 (lícito) -> 0
label_df["label"] = (label_df["class"] == 1).astype(int)

labeled_ids = set(label_df["txId"].values)
print(f"  Nós rotulados    : {len(labeled_ids)}")
print(f"  Fraude (label=1) : {label_df['label'].sum()}")
print(f"  Lícito (label=0) : {(label_df['label'] == 0).sum()}")
print(f"  Taxa de fraude   : {label_df['label'].mean():.3%}")

# ── 3. Reindexar nós (0-based) ───────────────────────────────────────────────
print("\nReindexando nós...")

# Ordena para reprodutibilidade
label_df = label_df.sort_values("txId").reset_index(drop=True)
id_map = {txid: idx for idx, txid in enumerate(label_df["txId"].values)}
N = len(id_map)
print(f"  Total de nós     : {N}")

# ── 4. Features ──────────────────────────────────────────────────────────────
print("\nPreparando features...")

feat_df = feat_df[feat_df["txId"].isin(labeled_ids)].copy()
feat_df["node_idx"] = feat_df["txId"].map(id_map)
feat_df = feat_df.sort_values("node_idx")

# Colunas de feature: todas exceto txId e node_idx
feature_cols = [c for c in feat_df.columns if c not in ("txId", "node_idx")]

# Remover a coluna de timestep (coluna 1 no CSV original) pois é temporal,
# não é feature do nó — opcional, mas melhora generalização
# (coluna índice 1 no feat_df original após renomear txId=0)
timestep_col = 1
if timestep_col in feature_cols:
    feature_cols.remove(timestep_col)

features = feat_df[feature_cols].values.astype(np.float32)

# Normalizar features (z-score por coluna)
mean = features.mean(axis=0, keepdims=True)
std  = features.std(axis=0, keepdims=True) + 1e-8
features = (features - mean) / std

print(f"  Shape das features: {features.shape}")

# ── 5. Labels ────────────────────────────────────────────────────────────────
labels = label_df["label"].values.astype(int)

# ── 6. Construir listas de adjacência ────────────────────────────────────────
print("\nConstruindo grafos de adjacência...")

# Filtrar arestas onde AMBOS os extremos estão no conjunto rotulado
edge_df = edge_df[
    edge_df["txId1"].isin(labeled_ids) & edge_df["txId2"].isin(labeled_ids)
].copy()

edge_df["src"] = edge_df["txId1"].map(id_map)
edge_df["dst"] = edge_df["txId2"].map(id_map)

print(f"  Arestas após filtro: {len(edge_df)}")

# Inicializa lista de adjacência com self-loop em todos os nós
adj_lists = [set() for _ in range(N)]
for i in range(N):
    adj_lists[i].add(i)  # self-loop garante que nenhum nó fica isolado
for _, row in edge_df.iterrows():
    s, d = int(row["src"]), int(row["dst"])
    adj_lists[s].add(d)
    adj_lists[d].add(s)

# PC-GNN usa 3 relações + homo. Como Elliptic tem só um tipo de aresta,
# usamos o mesmo grafo para todas as relações.
print("  Salvando adjlists...")
for name in ["elliptic_homo", "elliptic_r1", "elliptic_r2", "elliptic_r3"]:
    path = os.path.join(OUT_DIR, f"{name}_adjlists.pickle")
    with open(path, "wb") as f:
        pickle.dump(adj_lists, f)
    print(f"    Salvo: {path}")

# ── 7. Salvar features e labels ──────────────────────────────────────────────
np.save(os.path.join(OUT_DIR, "elliptic_feat.npy"), features)
np.save(os.path.join(OUT_DIR, "elliptic_labels.npy"), labels)
print(f"\n  Salvo: data/elliptic_feat.npy    shape={features.shape}")
print(f"  Salvo: data/elliptic_labels.npy  shape={labels.shape}")

print("\n✅ Pré-processamento concluído!")
print(f"   Nós: {N}  |  Features: {features.shape[1]}  |  Fraudes: {labels.sum()}/{N}")