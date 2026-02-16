import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

class DotaItemRecommender:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.fitted = False

    def fit(self, X, y):
        self.model.fit(X, y)
        self.fitted = True

    def predict(self, X):
        if not self.fitted:
            raise ValueError("Model not trained yet.")
        return self.model.predict(X)

    def save(self, path):
        joblib.dump(self.model, path)

    def load(self, path):
        self.model = joblib.load(path)
        self.fitted = True
