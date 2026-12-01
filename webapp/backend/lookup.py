"""Tables that stand in for two support vector machines.

A support vector machine stores rows of its training data. These tables hold only
its answers, so the shared models contain no participant records.
"""

import numpy as np

CLASSES = np.array([0, 1, 2])


class GenotypeTable:
    """One set of probabilities per APOE genotype. Exact."""

    def __init__(self, columns, probabilities):
        self.columns = columns
        self.probabilities = probabilities
        self.classes_ = CLASSES

    def predict_proba(self, X):
        return self.probabilities[X[self.columns].to_numpy().argmax(axis=1)]


class DemographicTable:
    """Probabilities on a fine grid of age and education for each sex."""

    def __init__(self, age, education, probabilities):
        self.age = age
        self.education = education
        self.probabilities = probabilities  # sex, age, education, class
        self.classes_ = CLASSES

    @staticmethod
    def position(grid, values):
        place = np.interp(values, grid, np.arange(len(grid)))
        low = np.minimum(place.astype(int), len(grid) - 2)
        return low, (place - low)[:, None]

    def predict_proba(self, X):
        table = self.probabilities[X["sex"].to_numpy().astype(int)]
        i, a = self.position(self.age, X["age"].to_numpy(float))
        j, e = self.position(self.education, X["education"].to_numpy(float))
        n = np.arange(len(X))
        return ((1 - a) * ((1 - e) * table[n, i, j] + e * table[n, i, j + 1])
                + a * ((1 - e) * table[n, i + 1, j] + e * table[n, i + 1, j + 1]))
