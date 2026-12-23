
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

def entropy(labels):
    p = pd.Series(labels, dtype="object").value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum()) if len(p) else 0.0

def gini_impurity(labels):
    p = pd.Series(labels, dtype="object").value_counts(normalize=True)
    return float(1 - (p ** 2).sum()) if len(p) else 0.0

def information_gain(data, feature, target):
    if data.empty:
        return 0.0
    weighted = sum(
        len(g) / len(data) * entropy(g[target])
        for _, g in data.groupby(feature, dropna=False)
    )
    return float(entropy(data[target]) - weighted)

def train_decision_tree(X, y, max_depth):
    return DecisionTreeClassifier(
        max_depth=max_depth,
        criterion="entropy",
        random_state=42
    ).fit(X, y)
