"""
basket_interface.py
-------------------
Phần code dùng CHUNG cho 2 notebook:
    01_train_pipeline_cosmetics.ipynb   (train LSTM next-basket)
    02_lime_explain_cosmetics.ipynb     (giải thích bằng LIME)

Vai trò giống `model_interface.py` của bộ gameID_221: notebook LIME chỉ gọi các hàm
ở đây, nên khi đổi model/đổi dữ liệu chỉ cần sửa file này.

Quy ước
-------
* "basket" = 1 phiên mua hàng (user_session). Các item trong 1 basket có cùng timestamp
  nên THỨ TỰ bên trong basket không có ý nghĩa -> mỗi basket được biểu diễn bằng
  vector trung bình Item2Vec của các item trong basket.
* Input của LSTM : (K_BASKETS, EMBED_DIM). Basket đệm (pad) ở ĐẦU chuỗi là vector 0
  và được Masking bỏ qua.
* Output của LSTM: softmax trên V sản phẩm (V = num_of_items), nhãn huấn luyện là
  phân phối đều trên các item của basket kế tiếp (soft label).
"""
import json
import os

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 1) Biểu diễn dữ liệu
# --------------------------------------------------------------------------- #

def basket_vector(items, E):
    """Vector đại diện 1 basket = trung bình embedding các item. items: list hash_value."""
    if len(items) == 0:
        return np.zeros(E.shape[1], dtype=np.float32)
    return E[np.asarray(items, dtype=np.int64)].mean(axis=0).astype(np.float32)


def gather_inputs(hist_idx, B):
    """
    hist_idx : (n, K) int, id basket trong B; -1 = pad
    B        : (n_baskets, d) vector của từng basket
    return   : (n, K, d) float32, pad = 0
    """
    hist_idx = np.asarray(hist_idx)
    X = B[np.maximum(hist_idx, 0)]
    X = np.where((hist_idx >= 0)[..., None], X, 0.0)
    return X.astype(np.float32)


# --------------------------------------------------------------------------- #
# 2) Đánh giá top-K
# --------------------------------------------------------------------------- #

def topk_from_scores(scores, k):
    """scores (n, V) -> (n, k) chỉ số sắp xếp giảm dần theo điểm."""
    part = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def predict_topk(model, X, k=20, batch_size=1024):
    """Dự đoán theo batch, chỉ giữ top-k để khỏi tốn RAM (V có thể lên hàng nghìn)."""
    out = []
    for s in range(0, len(X), batch_size):
        p = model.predict(X[s:s + batch_size], verbose=0)
        out.append(topk_from_scores(p, k))
    return np.vstack(out)


def rank_metrics(topk, targets, ks=(5, 10, 20)):
    """
    topk    : (n, >=max(ks)) item dự đoán, đã sắp xếp
    targets : list các list item thật của basket kế tiếp
    Hit@K    : basket kế tiếp có ÍT NHẤT 1 item nằm trong top-K  (tương đương 'accuracy top-5'
               của notebook game khi basket chỉ có 1 item)
    Recall@K : |top-K ∩ basket| / |basket|
    NDCG@K   : nhị phân, IDCG tính trên min(|basket|, K)
    """
    discounts = 1.0 / np.log2(np.arange(2, max(ks) + 2))
    res = {}
    for k in ks:
        hit, rec, ndcg = [], [], []
        for row, t in zip(topk, targets):
            ts = set(int(x) for x in t)
            rel = np.fromiter((int(x) in ts for x in row[:k]), dtype=float, count=k)
            nh = rel.sum()
            hit.append(float(nh > 0))
            rec.append(nh / len(ts))
            idcg = discounts[:min(len(ts), k)].sum()
            ndcg.append((rel * discounts[:k]).sum() / idcg)
        res[f"Hit@{k}"] = float(np.mean(hit))
        res[f"Recall@{k}"] = float(np.mean(rec))
        res[f"NDCG@{k}"] = float(np.mean(ndcg))
    return res


def popularity_topk(n, pop_scores, k):
    """Baseline 1: luôn gợi ý k item phổ biến nhất (theo tập train)."""
    top = np.argsort(-pop_scores)[:k]
    return np.tile(top, (n, 1))


def repeat_topk(hist_items, pop_scores, k):
    """
    Baseline 2: gợi ý lại các item user đã mua (basket gần nhất trước, trong cùng basket xếp theo
    độ phổ biến), thiếu thì bù bằng item phổ biến. hist_items: list (theo mẫu) của list basket.
    """
    pop_order = np.argsort(-pop_scores)
    out = np.zeros((len(hist_items), k), dtype=np.int64)
    for r, baskets in enumerate(hist_items):
        seen, cand = set(), []
        for items in reversed(baskets):  # basket gần nhất trước
            for it in sorted(items, key=lambda x: -pop_scores[x]):
                if it not in seen:
                    seen.add(it)
                    cand.append(it)
        for it in pop_order:
            if len(cand) >= k:
                break
            if it not in seen:
                seen.add(int(it))
                cand.append(int(it))
        out[r] = cand[:k]
    return out


# --------------------------------------------------------------------------- #
# 3) Nạp artifact cho notebook LIME
# --------------------------------------------------------------------------- #

def load_artifacts(config_path="./data_cosmetics/config.json"):
    """Trả về dict art gồm: config, E, baskets, product_info, test_meta, hash maps, model."""
    import tensorflow as tf  # import muộn để module vẫn import được khi chưa cài TF

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    art = {"config": config}
    art["E"] = np.load(config["EMBEDDINGS_PATH"])
    art["baskets"] = pd.read_pickle(config["BASKETS_PATH"])
    art["test_meta"] = pd.read_pickle(config["TEST_META_PATH"])
    art["product_info"] = pd.read_csv(config["PRODUCT_INFO_PATH"]).set_index("hash_value")

    hash_df = pd.read_csv(config["HASH_FILE_PATH"])
    art["hash_productID"] = dict(zip(hash_df.productID, hash_df.hash_value))
    art["reverse_hash_productID"] = dict(zip(hash_df.hash_value, hash_df.productID))
    art["model"] = tf.keras.models.load_model(config["WEIGHTS_PATH"])
    return art


def product_label(art, hash_value):
    """Nhãn dễ đọc: brand | #product_id | giá."""
    h = int(hash_value)
    info = art["product_info"]
    if h not in info.index:
        return f"item{h}"
    r = info.loc[h]
    brand = r["brand"] if isinstance(r["brand"], str) else "no-brand"
    return f"{brand} #{int(r['productID'])} (${r['price']:.2f})"


def get_instance(art, row):
    """
    row: 1 dòng của test_meta. Trả về
        hist_items : list K phần tử, mỗi phần tử là list hash_value của basket (pad -> [])
        n_pad      : số basket đệm ở đầu
        x          : (K, d) input của model
        target     : list hash_value của basket kế tiếp (ground truth)
    """
    E = art["E"]
    baskets = art["baskets"]
    K = art["config"]["K_BASKETS"]
    hist_items = []
    for b in row["hist_idx"]:
        hist_items.append([] if b < 0 else list(baskets.at[int(b), "items"]))
    n_pad = int(sum(1 for b in row["hist_idx"] if b < 0))
    x = np.stack([basket_vector(it, E) for it in hist_items]).astype(np.float32)
    assert x.shape[0] == K
    target = list(baskets.at[int(row["tgt_idx"]), "items"])
    return hist_items, n_pad, x, target


def predict_proba(model, X, batch_size=2048):
    """Xác suất softmax (n, V). Mọi lời gọi model của LIME đều đi qua hàm này."""
    out = []
    for s in range(0, len(X), batch_size):
        out.append(model.predict(np.asarray(X[s:s + batch_size], dtype=np.float32), verbose=0))
    return np.vstack(out)


def top_k_predictions(probs, k=10):
    idx = np.argsort(-probs)[:k]
    return [(int(i), float(probs[i])) for i in idx]


# --------------------------------------------------------------------------- #
# 4) LIME mức item (perturb theo "có/không có item trong lịch sử")
# --------------------------------------------------------------------------- #

def make_item_masks(m, num_samples, seed=42):
    """
    Mẫu nhị phân kiểu LimeTextExplainer: hàng 0 = instance gốc (toàn 1), các hàng sau xoá ngẫu nhiên
    từ 1..m-1 item.
    """
    rng = np.random.RandomState(seed)
    Z = np.ones((num_samples, m), dtype=np.int8)
    if m < 2:
        return Z
    sizes = rng.randint(1, m, num_samples - 1)
    for i, sz in enumerate(sizes):
        Z[i + 1, rng.choice(m, sz, replace=False)] = 0
    return Z


def masks_to_inputs(Z, feat_pos, feat_item, E, K):
    """
    Z         : (n, m) mặt nạ nhị phân của m cặp (vị trí basket, item)
    feat_pos  : (m,) vị trí basket (0..K-1) của từng cặp
    feat_item : (m,) hash_value item của từng cặp
    return    : (n, K, d); basket bị xoá hết item -> vector 0 (bị Masking bỏ qua)
    """
    n, d = Z.shape[0], E.shape[1]
    Ef = E[np.asarray(feat_item, dtype=np.int64)]
    X = np.zeros((n, K, d), dtype=np.float32)
    for p in range(K):
        cols = np.where(np.asarray(feat_pos) == p)[0]
        if len(cols) == 0:
            continue
        cnt = Z[:, cols].sum(axis=1, keepdims=True)
        X[:, p, :] = (Z[:, cols].astype(np.float32) @ Ef[cols]) / np.maximum(cnt, 1)
    return X
