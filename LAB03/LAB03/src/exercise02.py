
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier

def euclidean_distance(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b))

def knn_predict(X, y, query, k):
    if not 1 <= k <= len(X):
        raise ValueError("K phải từ 1 đến số mẫu")

    distances = [euclidean_distance(x, query) for x in X]
    indices = np.argsort(distances, kind="stable")[:k]
    votes = np.asarray(y)[indices]

    return int(np.sum(votes == 1) > np.sum(votes == 0))

def compute_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f)
    }

def build_classifiers():
    return {
        "tree": DecisionTreeClassifier(
            max_depth=5, random_state=42
        ),
        "knn": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=7)
        ),
        "nb": GaussianNB(),
        "baseline": DummyClassifier(strategy="most_frequent")
    }
