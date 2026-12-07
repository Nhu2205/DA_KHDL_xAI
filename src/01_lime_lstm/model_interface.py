"""
model_interface.py
===================
Lớp cầu nối DUY NHẤT giữa mô hình dự đoán (hiện tại là LSTM) và
notebook giải thích LIME (02_lime_explain.ipynb).

Ý tưởng: 02_lime_explain.ipynb không được phép biết bất cứ chi tiết
nào về LSTM / Item2Vec / Keras. Nó chỉ gọi các hàm ở file này và tin
vào 1 "hợp đồng" (contract) cố định:

    build_model_input(history_item_ids, ...) -> array shape (N_TIMESTEPS, N_FEATURES)
    predict_proba(model, batch)              -> array shape (num_samples, num_of_items)

Khi sau này đổi sang model khác (không phải LSTM, ví dụ Transformer,
GRU, hay 1 model không cần Item2Vec mà dùng one-hot/id trực tiếp...):

    - Nếu input shape / cách encode lịch sử thay đổi
      -> CHỈ sửa build_model_input() (và load_artifacts() nếu cần
         load thêm/khác artifact, ví dụ tokenizer thay vì Word2Vec)
    - Nếu cách gọi model để lấy xác suất thay đổi
      -> CHỈ sửa predict_proba()

02_lime_explain.ipynb giữ nguyên, không cần sửa dòng nào, miễn là
2 hàm trên vẫn giữ đúng shape input/output như hợp đồng ở trên.
"""

import json

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from tensorflow.keras.models import load_model


# ------------------------------------------------------------------
# 1. LOAD ARTIFACTS
# ------------------------------------------------------------------

def load_config(config_path="./data/config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts(config_path=None):
    """
    Load mọi thứ cần thiết để: lấy lịch sử user, dự đoán, và chạy LIME.

    Trả về:
        df                    : DataFrame giao dịch đã xử lý
        hash_itemID           : dict itemID (gốc) -> hash_value (int)
        reverse_hash_itemID   : dict hash_value (int) -> itemID (gốc)
        vecs                  : Item2Vec (Word2Vec) đã train
        model                 : model dự đoán item tiếp theo (hiện là Keras LSTM)
        config                : dict các thông số (N_TIMESTEPS, N_FEATURES, num_of_items, ...)
    """
    config = load_config(config_path)

    df = pd.read_csv(config["NEW_DATA_PATH"])

    df_hash = pd.read_csv(config["HASH_FILE_PATH"])
    hash_itemID = dict(zip(df_hash.itemID, df_hash.hash_value))
    reverse_hash_itemID = dict(zip(df_hash.hash_value, df_hash.itemID))

    vecs = Word2Vec.load(config["ITEM2VEC_PATH"])

    model = load_model(config["WEIGHTS_PATH"])

    return df, hash_itemID, reverse_hash_itemID, vecs, model, config


def load_lime_background_data(config):
    """
    Dữ liệu nền (background/training data) mà LIME's RecurrentTabularExplainer
    cần để tính kernel width & phân phối discretize. Không cần toàn bộ
    X_train, chỉ cần một mẫu đại diện (đã được lưu sẵn từ notebook train).
    """
    return np.load(config["LIME_BACKGROUND_DATA_PATH"])


# ------------------------------------------------------------------
# 2. LỊCH SỬ GIAO DỊCH CỦA 1 USER
# ------------------------------------------------------------------

def get_user_recent_history(df, user_id, n_timesteps):
    """
    Lấy N giao dịch gần nhất của user_id (sắp xếp theo timestamp).

    Trả về:
        history_item_ids   : list N itemID gần nhất (dùng làm input cho model)
        true_next_item_id  : itemID mà user thực sự mua ngay sau đó (ground truth)

    Ném ValueError nếu user không đủ N+1 giao dịch.
    """
    subdf_user = (
        df[df.userID == user_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if len(subdf_user) < n_timesteps + 1:
        raise ValueError(
            f"User '{user_id}' chỉ có {len(subdf_user)} giao dịch, "
            f"cần tối thiểu {n_timesteps + 1} giao dịch "
            f"({n_timesteps} làm lịch sử + 1 làm nhãn thật) để chạy LIME."
        )

    recent_window = subdf_user.iloc[-(n_timesteps + 1):].reset_index(drop=True)

    history_item_ids = recent_window["itemID"].iloc[:n_timesteps].tolist()
    true_next_item_id = recent_window["itemID"].iloc[n_timesteps]

    return history_item_ids, true_next_item_id


# ------------------------------------------------------------------
# 3. CONTRACT VỚI MODEL (đây là 2 hàm cần sửa khi đổi model)
# ------------------------------------------------------------------

def build_model_input(history_item_ids, hash_itemID, vecs, config):
    """
    Chuyển N itemID (thứ tự thời gian tăng dần) thành input đúng shape
    mà model HIỆN TẠI (LSTM + Item2Vec) cần: (N_TIMESTEPS, N_FEATURES).

    *** SỬA HÀM NÀY nếu model mới cần encode lịch sử khác đi
    (VD: one-hot, id trực tiếp, thêm side-feature, tokenizer khác...) ***
    """
    history_hash = [hash_itemID[item_id] for item_id in history_item_ids]

    instance = np.array(
        [vecs.wv[str(h)] for h in history_hash],
        dtype=np.float32,
    )

    assert instance.shape == (config["N_TIMESTEPS"], config["N_FEATURES"]), (
        f"Input shape {instance.shape} không khớp "
        f"({config['N_TIMESTEPS']}, {config['N_FEATURES']}) mà model cần."
    )

    return instance, history_hash


def predict_proba(model, batch):
    """
    Contract bắt buộc để LIME dùng được:
        input  batch : shape (num_samples, N_TIMESTEPS, N_FEATURES)
        output       : shape (num_samples, num_of_items) - xác suất từng item

    *** SỬA HÀM NÀY nếu đổi sang model khác (framework khác, cần thêm
    bước tiền xử lý riêng, batch input khác dạng...) ***
    """
    return model.predict(batch, verbose=0)


def top_k_predictions(probs, k=5):
    """
    probs: vector 1D xác suất, shape (num_of_items,)
    Trả về list k tuple (hash_value, prob), sắp xếp giảm dần theo prob.
    """
    idx = probs.argsort()[-1:-(k + 1):-1]
    return list(zip(idx, probs[idx]))
