# Keras classifier wrapped as a scikit-learn estimator (works inside Pipeline and joblib).
# Kept in its own file so both parking_project.py and app.py can import the SAME class
# (required for loading the saved model).
import os
import tempfile

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

SEED = 42


class KerasNet(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=(128, 64), dropout=0.3, batchnorm=False,
                 epochs=25, batch_size=256):
        self.hidden = hidden
        self.dropout = dropout
        self.batchnorm = batchnorm
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):
        import tensorflow as tf
        from tensorflow.keras import layers, models
        tf.keras.utils.set_random_seed(SEED)
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        m = models.Sequential([layers.Input(shape=(X.shape[1],))])
        for units in self.hidden:
            m.add(layers.Dense(units, activation="relu"))
            if self.batchnorm:
                m.add(layers.BatchNormalization())
            m.add(layers.Dropout(self.dropout))
        m.add(layers.Dense(len(self.classes_), activation="softmax"))
        m.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
        h = m.fit(X, y, epochs=self.epochs, batch_size=self.batch_size,
                  validation_split=0.1, verbose=0)
        self.model_ = m
        self.history_ = h.history
        return self

    def predict_proba(self, X):
        return self.model_.predict(np.asarray(X, dtype="float32"), verbose=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # --- make the pipeline savable with joblib ---
    def __getstate__(self):
        state = dict(super().__getstate__())
        model = state.get("model_")
        if model is not None:
            path = os.path.join(tempfile.mkdtemp(), "m.keras")
            model.save(path)
            with open(path, "rb") as f:
                state["model_bytes"] = f.read()
            state["model_"] = None
        return state

    def __setstate__(self, state):
        state = dict(state)
        blob = state.pop("model_bytes", None)
        super().__setstate__(state)
        if blob is not None:
            from tensorflow.keras.models import load_model
            path = os.path.join(tempfile.mkdtemp(), "m.keras")
            with open(path, "wb") as f:
                f.write(blob)
            self.model_ = load_model(path)
