import numpy as np


def run_m1(Ffit, yfit, Ftest, n_classes, seed, cfg, **_):

    """
    Random Forest sobre atributos clássicos extraídos de X.

    Retorna (proba, modelo, info): probabilidades (N_test, n_classes), o modelo treinado e um
    dicionário serializável com a importância de cada atributo.
    """

    from sklearn.ensemble import RandomForestClassifier

    rf = RandomForestClassifier(
        n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"], max_features=cfg["max_features"],
        n_jobs=cfg["n_jobs"], random_state=seed,
    )

    rf.fit(Ffit, yfit)
    proba = np.zeros((len(Ftest), n_classes), dtype=np.float32)
    proba[:, rf.classes_] = rf.predict_proba(Ftest)

    info = {"feature_importances": [float(v) for v in rf.feature_importances_]}
    return proba, rf, info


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


def run_m2(Xfit, yfit, Xtest, n_classes, seed, cfg, Xval=None, yval=None, **_):

    """
    CNN 1D sobre o sinal bruto (normalizado). A parada antecipada usa só a validação interna e
    restaura os pesos da melhor época.

    Retorna (proba, modelo, info): probabilidades (N_test, n_classes), o modelo treinado e um
    dicionário serializável com o histórico de treino. A sessão do Keras NÃO é encerrada aqui
    (o modelo ainda precisa ser salvo): chame release_m2() depois.
    """

    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    if cfg.get("deterministic_ops"):
        tf.config.experimental.enable_op_determinism()

    model = build_wdcnn(Xfit.shape[1], n_classes, cfg)
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["early_stopping_patience"],
                                        restore_best_weights=True)]
    history = model.fit(Xfit[..., None], yfit, validation_data=(Xval[..., None], yval),
                        epochs=cfg["epochs"], batch_size=cfg["batch_size"], callbacks=cb, verbose=0,
                        shuffle=True)
    proba = model.predict(Xtest[..., None], batch_size=256, verbose=0)

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    info = {
        "history": hist,
        "epochs_run": len(hist["val_loss"]),
        "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
        "n_params": int(model.count_params()),
    }
    return proba.astype(np.float32), model, info


def release_m2():

    """
    Encerra a sessão do Keras para liberar memória entre as execuções.
    """

    from tensorflow import keras
    keras.backend.clear_session()


def save_model(name: str, model, directory) -> str:

    """
    Salva o modelo treinado em `directory` (M1: .joblib; M2: .keras). Retorna o nome do arquivo.
    """

    if name == "M1":
        import joblib
        filename = "M1.joblib"
        joblib.dump(model, directory / filename)
    else:
        filename = "M2.keras"
        model.save(directory / filename)
    return filename


RUNNERS = {"M1": run_m1, "M2": run_m2}