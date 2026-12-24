import numpy as np

from src.components.features import extract_features


def run_m1(Xfit, yfit, Xtest, n_classes: int, seed: int, cfg: dict, **_) -> np.ndarray:

    """
    Random Forest sobre atributos clássicos extraídos de X. Retorna probabilidades (N_test, n_classes).
    """

    from sklearn.ensemble import RandomForestClassifier

    Ffit = extract_features(Xfit, cfg["n_bands"])
    Ftest = extract_features(Xtest, cfg["n_bands"])
    rf = RandomForestClassifier(
        n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"], max_features=cfg["max_features"],
        n_jobs=cfg["n_jobs"], random_state=seed,
    )
    rf.fit(Ffit, yfit)
    proba = np.zeros((len(Xtest), n_classes), dtype=np.float32)
    proba[:, rf.classes_] = rf.predict_proba(Ftest)      # garante colunas para todas as classes
    return proba


def build_wdcnn(input_len: int, n_classes: int, cfg: dict):

    """
    WDCNN (Zhang et al., 2017): 1ª convolução larga (kernel 64, passo 16) + blocos conv(3)/BN/ReLU/pool,
    seguidos de cabeça densa. Com 2048 amostras e 4 classes tem ~53 mil parâmetros.
    """

    from tensorflow import keras
    from tensorflow.keras import layers

    f = cfg["filters"]
    inp = keras.Input(shape=(input_len, 1))
    x = layers.Conv1D(f[0], cfg["first_kernel"], strides=cfg["first_stride"], padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool1D(2)(x)
    for nf in f[1:]:
        x = layers.Conv1D(nf, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPool1D(2)(x)
    x = layers.Flatten()(x)
    for u in cfg["dense_units"]:
        x = layers.Dense(u, activation="relu")(x)
        x = layers.Dropout(cfg["dropout"])(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="wdcnn")
    model.compile(optimizer=keras.optimizers.Adam(cfg["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def run_m2(Xfit, yfit, Xtest, n_classes: int, seed: int, cfg: dict, Xval=None, yval=None, **_) -> np.ndarray:
    
    """
    CNN 1D sobre o sinal bruto (normalizado). A parada antecipada usa só a validação interna.
    """

    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    if cfg.get("deterministic_ops"):
        tf.config.experimental.enable_op_determinism()

    model = build_wdcnn(Xfit.shape[1], n_classes, cfg)
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["early_stopping_patience"],
                                        restore_best_weights=True)]
    model.fit(Xfit[..., None], yfit, validation_data=(Xval[..., None], yval),
              epochs=cfg["epochs"], batch_size=cfg["batch_size"], callbacks=cb, verbose=0,
              shuffle=True)
    proba = model.predict(Xtest[..., None], batch_size=256, verbose=0)
    keras.backend.clear_session()
    return proba.astype(np.float32)


RUNNERS = {"M1": run_m1, "M2": run_m2}