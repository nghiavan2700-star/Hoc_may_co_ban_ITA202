from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np


class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X)

        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)

        iqr = q3 - q1

        self.lower = q1 - 1.5 * iqr
        self.upper = q3 + 1.5 * iqr

        return self

    def transform(self, X):
        X = np.asarray(X)
        return np.clip(X, self.lower, self.upper)