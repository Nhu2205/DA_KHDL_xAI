"""
model_interface.py
------------------
Interface & Contract tối giản kết nối giữa mô hình dự đoán và TimeSHAP (XAI).
"""

from pathlib import Path
import hashlib
import pickle
import numpy as np

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError as exc:
    TF_IMPORT_ERROR = exc
    tf = None
    HAS_TF = False


if HAS_TF:
    @tf.keras.utils.register_keras_serializable()
    class FeatureSliceCast(tf.keras.layers.Layer):
        """Trích xuất cột đặc trưng tại vị trí index và ép kiểu sang int32."""
        def __init__(self, index, **kwargs):
            super().__init__(**kwargs)
            self.index = int(index)

        def call(self, inputs):
            return tf.cast(inputs[:, :, self.index], tf.int32)

        def get_config(self):
            config = super().get_config()
            config.update({"index": self.index})
            return config


    @tf.keras.utils.register_keras_serializable()
    class NumericTransform(tf.keras.layers.Layer):
        """Trích xuất 2 đặc trưng số (Price & TimeDelta) và áp dụng log1p(relu(x))."""
        def __init__(self, numeric_start, **kwargs):
            super().__init__(**kwargs)
            self.numeric_start = int(numeric_start)

        def call(self, inputs):
            num_cols = inputs[:, :, self.numeric_start:self.numeric_start + 2]
            return tf.math.log1p(tf.nn.relu(num_cols))

        def get_config(self):
            config = super().get_config()
            config.update({"numeric_start": self.numeric_start})
            return config


    @tf.keras.utils.register_keras_serializable()
    class ValidStepMask(tf.keras.layers.Layer):
        """Tạo mask boolean cho các timestep hợp lệ (productPrice > 0)."""
        def __init__(self, numeric_start, **kwargs):
            super().__init__(**kwargs)
            self.numeric_start = int(numeric_start)

        def call(self, inputs):
            return inputs[:, :, self.numeric_start] > 0

        def get_config(self):
            config = super().get_config()
            config.update({"numeric_start": self.numeric_start})
            return config


def require_tensorflow():
    if not HAS_TF:
        raise RuntimeError("TensorFlow is required to build or load the research GRU.") from TF_IMPORT_ERROR


def build_gru_model(max_len, F, cat_vocabs, cat_features, n_items, emb_dim_item=16, seed=42, *,
                    compile_model=True):
    """
    Xây dựng kiến trúc mô hình GRU4Rec sử dụng các Custom Layer từ model_interface.
    """
    require_tensorflow()

    tf.keras.utils.set_random_seed(seed)
    numeric_start = 1 + len(cat_features)
    inputs = tf.keras.Input(shape=(max_len, F), name='sequence_input')

    item_col = FeatureSliceCast(index=0, name='item_col_cast')(inputs)
    item_emb = tf.keras.layers.Embedding(n_items, emb_dim_item, name='item_embedding')(item_col)

    cat_embeds = []
    for idx, vocab in enumerate(cat_vocabs, start=1):
        dim = min(8, max(2, vocab // 2))
        c_col = FeatureSliceCast(index=idx, name=f'{cat_features[idx - 1]}_cast')(inputs)
        emb = tf.keras.layers.Embedding(vocab, dim, name=f'{cat_features[idx - 1]}_emb')(c_col)
        cat_embeds.append(emb)

    numeric_trans = NumericTransform(numeric_start=numeric_start, name='numeric_trans')(inputs)
    valid_mask = ValidStepMask(numeric_start=numeric_start, name='valid_mask')(inputs)

    concat_features = tf.keras.layers.Concatenate(axis=-1)([item_emb, *cat_embeds, numeric_trans])
    gru_out = tf.keras.layers.GRU(64, return_sequences=True, name='gru_layer')(concat_features, mask=valid_mask)
    outputs = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(n_items, activation='softmax'), name='next_item_softmax'
    )(gru_out)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name='gru4rec_model')
    if compile_model:
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss='sparse_categorical_crossentropy',
                      weighted_metrics=['accuracy'])
    return model


def checkpoint_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_artifacts(model_dir="saved_models"):
    """Load a trained GRU and its matching metadata from a trusted directory."""
    save_path = Path(model_dir).resolve()
    artifacts_file = save_path / "artifacts.pkl"
    if not artifacts_file.is_file():
        raise FileNotFoundError(f"Missing artifacts: {artifacts_file}")
    candidates = [save_path / name for name in
                  ("gru_model.keras", "gru_model.weights.h5", "gru_model.h5")]
    checkpoint = next((path for path in candidates if path.is_file()), None)
    if checkpoint is None:
        raise FileNotFoundError(f"No GRU checkpoint in {save_path}; expected one of {candidates}")
    require_tensorflow()
    with artifacts_file.open("rb") as stream:
        artifacts = pickle.load(stream)

    try:
        max_len = artifacts["max_len"]
        cat_features = artifacts["cat_features"]
        seq_cols = artifacts["seq_cols"]
        n_items = artifacts["n_items"]
        item_map = artifacts["hash_to_item"]
        category_maps = [artifacts["category_maps"][name] for name in cat_features]
        cat_vocabs = [len(mapping) for mapping in category_maps]
        if list(seq_cols) != ["hash_value", *cat_features, "productPrice", "time_delta"]:
            raise ValueError("Unexpected ordered sequence features")
        if set(item_map) != set(range(n_items)) or len(set(item_map.values())) != n_items:
            raise ValueError("Item mapping must be contiguous and one-to-one")
        if any(not mapping or set(mapping) != set(range(len(mapping))) or
               len(set(mapping.values())) != len(mapping) for mapping in category_maps):
            raise ValueError("Categorical mappings must be contiguous and one-to-one")
        expected_digest = artifacts.get("checkpoint_sha256")
        if expected_digest and checkpoint_digest(checkpoint) != expected_digest:
            raise ValueError("Checkpoint hash differs from artifacts.pkl")

        if checkpoint.name.endswith(".weights.h5"):
            model = build_gru_model(
                max_len, len(seq_cols), cat_vocabs, cat_features, n_items, compile_model=False,
            )
            model.load_weights(checkpoint, skip_mismatch=False)
        else:
            model = tf.keras.models.load_model(checkpoint, compile=False)
        if model.input_shape[1:] != (max_len, len(seq_cols)) or model.output_shape[1:] != (max_len, n_items):
            raise ValueError(f"Model shape does not match metadata: {model.input_shape} -> {model.output_shape}")
        if not isinstance(model.get_layer("gru_layer"), tf.keras.layers.GRU) or not model.get_layer("gru_layer").return_sequences:
            raise ValueError("Expected a many-to-many GRU")
        if model.get_layer("item_embedding").input_dim != n_items or model.get_layer("item_col_cast").index != 0:
            raise ValueError("Item embedding does not match item metadata")
        for idx, (name, vocab) in enumerate(zip(cat_features, cat_vocabs), start=1):
            if model.get_layer(f"{name}_emb").input_dim != vocab or model.get_layer(f"{name}_cast").index != idx:
                raise ValueError(f"Embedding does not match categorical metadata for {name}")
        mask = model.get_layer("valid_mask")
        if not isinstance(mask, ValidStepMask) or mask.numeric_start != len(seq_cols) - 2:
            raise ValueError("Model mask does not match the productPrice feature")
    except Exception as exc:
        raise ValueError(f"Cannot use checkpoint {checkpoint} with {artifacts_file}: {exc}") from exc

    print(f"Loaded {checkpoint} | {type(model).__name__} / {model.name} | "
          f"input={model.input_shape} | output={model.output_shape}")
    if not expected_digest:
        print("Legacy artifacts lack a checkpoint hash; validated model structure and vocabularies.")
    return model, artifacts


def build_model_input(instance):
    """Convert one history or a batch of histories to a nonempty float32 tensor."""
    arr = np.asarray(instance, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or not all(arr.shape) or not np.isfinite(arr).all():
        raise ValueError("Expected a finite, nonempty (batch, time, features) array")
    return arr


def last_valid_indices(mask):
    """Return each row's last valid position, including masks with internal gaps."""
    indices = np.where(mask, np.arange(mask.shape[1]), -1).max(axis=1)
    if (indices < 0).any():
        raise ValueError("Each sequence must contain at least one valid event")
    return indices


def validate_probabilities(probs):
    if (not np.isfinite(probs).all() or (probs < 0).any() or
            not np.allclose(probs.sum(axis=-1), 1, rtol=1e-5, atol=1e-6)):
        raise ValueError("Model returned invalid probabilities")


def predict_distribution(model, batch):
    """Return (batch, n_items) next-item probabilities at the last valid event."""
    inputs = build_model_input(batch)
    _, max_len, n_features = model.input_shape
    if inputs.shape[-1] != n_features or inputs.shape[1] > max_len:
        raise ValueError(f"Input {inputs.shape} is incompatible with {model.input_shape}")
    price_column = model.get_layer("valid_mask").numeric_start
    last = last_valid_indices(inputs[:, :, price_column] > 0)
    inputs = np.pad(inputs, ((0, 0), (0, max_len - inputs.shape[1]), (0, 0)))
    scores = []
    for start in range(0, len(inputs), 256):
        chunk = inputs[start:start + 256]
        probs = np.asarray(model(chunk, training=False))
        scores.append(probs[np.arange(len(chunk)), last[start:start + len(chunk)]])
    distribution = np.concatenate(scores)
    validate_probabilities(distribution)
    return distribution


def predict_proba(model, batch, target_class):
    """Return (batch, 1) probabilities for one fixed target class."""
    if not isinstance(target_class, (int, np.integer)) or not 0 <= target_class < model.output_shape[-1]:
        raise ValueError(f"Invalid target class: {target_class}")
    return predict_distribution(model, batch)[:, target_class:target_class + 1]


def top_k_predictions(probs, k=5):
    return np.argsort(-probs, axis=-1, kind="stable")[..., :k]


def pack_sequences(sequences, max_len, n_features):
    """Shift each user's events by one and right-pad inputs, labels and weights."""
    X = np.zeros((len(sequences), max_len, n_features), dtype=np.float32)
    Y = np.zeros((len(sequences), max_len), dtype=np.int64)
    W = np.zeros((len(sequences), max_len), dtype=np.float32)
    for i, events in enumerate(sequences):
        recent = events[-(max_len + 1):]
        length = len(recent) - 1
        X[i, :length] = recent[:-1]
        Y[i, :length] = recent[1:, 0]
        W[i, :length] = 1
    return X, Y, W


def calculate_average_event(X_train, W_train, cat_cols):
    """Construct the standard mode/median baseline from valid training inputs."""
    valid_events = X_train[W_train.astype(bool)]
    if not len(valid_events):
        raise ValueError("No valid training events for the baseline")
    average_event = np.median(valid_events, axis=0, keepdims=True).astype(np.float32)
    for idx in cat_cols:
        average_event[0, idx] = np.bincount(valid_events[:, idx].astype(int)).argmax()
    return average_event


def representative_event(X_train, W_train, cat_cols, average_event):
    """Find a real training row nearest the standard baseline in mixed-feature distance."""
    events = X_train[W_train.astype(bool)]
    num_cols = [idx for idx in range(events.shape[-1]) if idx not in cat_cols]
    distances = (events[:, cat_cols] != average_event[:, cat_cols]).sum(axis=1, dtype=float)
    numeric = np.log1p(events[:, num_cols])
    scale = np.quantile(numeric, .75, axis=0) - np.quantile(numeric, .25, axis=0)
    distances += (np.abs(numeric - np.log1p(average_event[:, num_cols])) /
                  np.where(scale > 0, scale, 1)).sum(axis=1)
    nearest = distances.argmin()
    return events[nearest:nearest + 1]


class ModelWrapper:
    """Expose next-item distributions and a fixed-class callback for TimeSHAP."""

    def __init__(self, model_dir="saved_models"):
        self.model, self.artifacts = load_artifacts(model_dir)
        self.cat_features = self.artifacts["cat_features"]
        self.seq_cols = self.artifacts["seq_cols"]
        self.hash_to_item = self.artifacts["hash_to_item"]
        self.n_items = self.artifacts["n_items"]
        self.max_len = self.artifacts["max_len"]

    def build_model_input(self, instance):
        return build_model_input(instance)

    def predict_distribution(self, batch):
        return predict_distribution(self.model, batch)

    def predict_proba(self, batch, target_class):
        return predict_proba(self.model, batch, target_class)

    def get_prediction_fn(self, target_class):
        def prediction_score(batch):
            return self.predict_proba(batch, target_class)
        return prediction_score
