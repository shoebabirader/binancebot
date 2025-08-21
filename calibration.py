import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from typing import Literal

class ProbabilityCalibrator:
    def __init__(self, method: Literal['isotonic','platt']='isotonic'):
        self.method = method
        self.model = None
    
    def fit(self, y_scores: np.ndarray, y_true: np.ndarray):
        y_scores = y_scores.reshape(-1)
        y_true = y_true.astype(int).reshape(-1)
        if self.method == 'isotonic':
            self.model = IsotonicRegression(out_of_bounds='clip')
            self.model.fit(y_scores, y_true)
        else:
            lr = LogisticRegression(solver='lbfgs')
            lr.fit(y_scores.reshape(-1,1), y_true)
            self.model = lr
        return self
    
    def predict(self, y_scores: np.ndarray) -> np.ndarray:
        y_scores = y_scores.reshape(-1)
        if self.method == 'isotonic':
            return self.model.predict(y_scores)
        else:
            return self.model.predict_proba(y_scores.reshape(-1,1))[:,1]


