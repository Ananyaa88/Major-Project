"""
STEP 5 - train a small CNN on the log-mel spectrograms (v2: with augmentation).

v2 changes
  * Training-time augmentation (random loudness, random time shift, light noise) so the model cannot
    rely on exact recording level or exact position of the shot. Switch off with C.AUGMENT = False.
  * Class imbalance handled with per-sample weights inside the tf.data pipeline.
Everything else as before: standardisation with TRAIN mean/std, EarlyStopping on val_loss, best model saved
to models/best_model.keras and exported to models/model.tflite.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models

import config as C


def build_model(input_shape, n_classes):
    inp = layers.Input(shape=input_shape)
    x = inp
    for filters in (16, 32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    if n_classes == 2:
        out = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
        metrics = ["accuracy", tf.keras.metrics.AUC(name="auc"),
                   tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")]
    else:
        out = layers.Dense(n_classes, activation="softmax")(x)
        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(C.LEARNING_RATE), loss=loss, metrics=metrics)
    return model


def make_train_dataset(X, y, weight_per_class, std):
    """tf.data pipeline: shuffle -> augment -> batch. x is (n_mels, frames, 1) in standardised dB."""
    w = np.array([weight_per_class[int(c)] for c in y], dtype="float32")
    ds = tf.data.Dataset.from_tensor_slices((X.astype("float32"), y, w)).shuffle(len(X), seed=C.SEED)

    def augment(x, label, weight):
        if C.AUGMENT:
            shift = tf.random.uniform([], -C.AUG_MAX_SHIFT_FRAMES, C.AUG_MAX_SHIFT_FRAMES + 1, dtype=tf.int32)
            x = tf.roll(x, shift, axis=1)                                   # time axis
            x = x + tf.random.uniform([], -C.AUG_GAIN_DB, C.AUG_GAIN_DB) / std   # +/- dB loudness
            x = x + tf.random.normal(tf.shape(x), stddev=C.AUG_NOISE_STD)
        return x, label, weight

    return ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(C.BATCH_SIZE).prefetch(1)


def main():
    tf.keras.utils.set_random_seed(C.SEED)
    stats = json.loads((C.FEATURE_DIR / "stats.json").read_text())
    classes = json.loads((C.FEATURE_DIR / "labels.json").read_text())
    mean, std = stats["mean"], stats["std"]

    X_tr = (np.load(C.FEATURE_DIR / "X_train.npy") - mean) / std
    y_tr = np.load(C.FEATURE_DIR / "y_train.npy")
    X_va = (np.load(C.FEATURE_DIR / "X_val.npy") - mean) / std
    y_va = np.load(C.FEATURE_DIR / "y_val.npy")

    present = np.unique(y_tr)
    weights = compute_class_weight("balanced", classes=present, y=y_tr)
    weight_per_class = {int(c): float(w) for c, w in zip(present, weights)}
    print("class weights:", weight_per_class, "| augmentation:", C.AUGMENT)

    model = build_model(X_tr.shape[1:], len(classes))
    model.summary()
    train_ds = make_train_dataset(X_tr, y_tr, weight_per_class, std)

    ckpt = str(C.MODEL_DIR / "best_model.keras")
    cbs = [
        callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True),
        callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    hist = model.fit(train_ds, validation_data=(X_va, y_va), epochs=C.EPOCHS, callbacks=cbs, verbose=2)

    pd.DataFrame(hist.history).to_csv(C.REPORT_DIR / "training_history.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="val")
    ax[1].set_title("accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(C.REPORT_DIR / "training_curves.png", dpi=150); plt.close(fig)

    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        (C.MODEL_DIR / "model.tflite").write_bytes(conv.convert())
        print("[info] TFLite model saved")
    except Exception as e:
        print(f"[warn] TFLite export failed ({e}) - the .keras model is still saved")
    print(f"[done] best model -> {ckpt}")


if __name__ == "__main__":
    main()
